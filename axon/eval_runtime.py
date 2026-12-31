"""Per-source workers. Generated text is only graded as data and never executed."""

import hashlib
import json
import os
import sys
import time

from . import catalog, jobs, tracing
from .chat_engine import Chat, Conversation, Message
from .evaluation import Evaluation
from .structure import digest, structure


def request(src, rev, device, prompt, tokens):
    return Chat(
        model_id=src.model_id,
        revision=rev,
        run_id=src.run_id,
        messages=[Message(role="user", content=prompt)],
        tokens=tokens,
        device=device,
        context=2048,
        sampling="off",
    )


def predict(session, q):
    text = ""
    for event in session.turn(q):
        if event["event"] == "ready":
            ready = event
        elif event["event"] == "token":
            text = event["text"]
        elif event["event"] == "end":
            end = event
    return text, ready, end


def capability(q, src, revision, send, offset=0):
    cases = q.questions()
    session = Conversation(request(src, revision, q.device, cases[0].prompt, q.tokens))
    try:
        if src.adapter and session.adapter != src.adapter:
            raise ValueError("Adapter digest changed")
        send(dict(event="loaded", device=session.engine.device, adapter=session.adapter))
        for i, case in enumerate(cases):
            if i < offset:
                continue
            spec = request(src, revision, q.device, case.prompt, q.tokens)
            ids, _, _ = session.inputs(spec)
            output, ready, end = predict(session, spec)
            row = dict(
                index=i,
                passed=case.accepts(output) and end["reason"] == "stop",
                format_only=end["reason"] == "stop" and case.format_only(output),
                inputs=ready["inputs"],
                generated=end["generated"],
                finish=end["reason"],
                input_format=ready["format"],
                input_ids=digest([int(t) for t in ids]),
                reply_sha256=hashlib.sha256(output.encode()).hexdigest(),
                elapsed_ms=round(end["elapsed_ms"], 2),
            )
            if q.keep_outputs:
                row["reply"] = output
            send({"event": "row", "row": row})
        if src.run_id and tracing._adapter(session.model, src.run_id)[1] != session.adapter:
            raise ValueError("Adapter changed during evaluation")
        return {"status": "scored"}
    finally:
        session.close()


def compatibility(q, src, revision, send):
    model = catalog.lookup(src.model_id)
    view = structure(model)
    if view["revision"] != revision:
        raise ValueError("Checkpoint changed during the compatibility check")
    n = model.layers
    if len(view["layers"]) != n or not view["tensors"]:
        raise ValueError("Missing or incomplete decoder topology")
    facts = dict(
        tensors=len(view["tensors"]),
        blocks=n,
        width=model.width,
        topology=view["topology"],
        editable=not model.reason,
    )
    send({"event": "stage", "message": "Read architecture"})
    if not model.traceable:
        return {**facts, "status": "inspection_only", "error": model.trace_reason}
    prompt = "Name a city and its country."
    spec = tracing.Trace(
        model_id=model.id,
        run_id=src.run_id,
        revision=revision,
        prompt=prompt,
        tokens=4,
        graph=True,
        device=q.device,
        focus_layer=n // 2,
        verify=True,
    )
    observed = []
    graphs = nodes = vectors = prediction_gaps = graph_passes = eligible = 0
    send({"event": "stage", "message": "Measuring block outputs and runtime graph"})
    for e in tracing.measure(spec):
        if e["event"] == "prompt":
            head = e
            if src.adapter and src.adapter != e["adapter"]:
                raise ValueError("Adapter digest changed")
        elif e["event"] == "graph":
            graphs += 1
            nodes += len(e["nodes"])
        elif e["event"] == "step":
            # A decoder may prune early prompt outputs at the final block.
            # Require all active blocks at every actual prediction instead.
            prediction_gaps += sum(v is None for v in e["rows"][-1])
            eligible += sum(row[spec.focus_layer] is not None for row in e["rows"])
            graph_passes += int(e["graph"] is not None and 0 <= e["graph"] < graphs)
            vectors += sum(v is not None for v in e["vectors"])
            observed.append([e["next"][0][0], e["scores_sha256"]])
        elif e["event"] == "end":
            end = e
    if not observed or not end["measured"] or not vectors:
        raise ValueError("Incomplete observation")
    send({"event": "stage", "message": "Checking scores without observation"})
    (ordinary,) = tracing.plain(spec)
    result = tracing.compare(
        observed, ordinary, [i for i, _ in head["tokens"]], head["adapter"], end["output"]
    )
    facts.update(
        device=head["device"],
        profile=head["profile"],
        input_format=head["input_format"],
        adapter=head["adapter"],
        positions=end["positions"],
        predictions=len(observed),
        graphs=graphs,
        nodes=nodes,
        measured=end["measured"],
        missing=end["missing"],
        routed=end["routed"],
        vectors=vectors,
        graph_passes=graph_passes,
        prediction_gaps=prediction_gaps,
        eligible=eligible,
        verification=result,
    )
    send({"event": "stage", "message": "Checking two chat turns"})
    chat = request(src, revision, q.device, prompt, 4)
    session = Conversation(chat)
    try:
        if session.adapter != head["adapter"]:
            raise ValueError("Adapter changed before the second check")
        text, ready, first = predict(session, chat)
        if text.strip():
            second = chat.model_copy(
                update={
                    "messages": [
                        *chat.messages,
                        Message(role="assistant", content=text),
                        Message(role="user", content="Name another city."),
                    ]
                }
            )
            _, next_ready, follow = predict(session, second)
            facts["chat"] = bool(
                not next_ready["dropped"]
                and follow["predictions"]
                and next_ready["inputs"] > ready["inputs"]
            )
        else:
            facts["chat"] = False
        facts["chat_format"] = ready["format"]
    finally:
        session.close()
    passed = (
        result["status"] == "match"
        and facts["chat"]
        and not prediction_gaps
        and graph_passes == len(observed)
        and nodes > 0
        and vectors == eligible
    )
    return {**facts, "status": "passed" if passed else "review"}


def worker():
    # Keep third-party progress output out of the protocol.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)

        def send(message):
            stream.write(json.dumps(message, allow_nan=False).encode() + b"\n")
            stream.flush()

        try:
            run, index, offset = sys.argv[1:]
            root = jobs.directory(run)
            q = Evaluation.model_validate_json((root / "recipe.json").read_bytes())
            src = q.sources[int(index)]
            revision = jobs.raw(root)["sources"][int(index)]["revision"]
            started = time.monotonic()
            model = catalog.lookup(src.model_id)
            if digest(model.signature()) != revision:
                raise ValueError("Checkpoint changed since submission")
            if q.suite == "compatibility":
                info = compatibility(q, src, revision, send)
            else:
                info = capability(q, src, revision, send, int(offset))
            send(
                {
                    "event": "end",
                    "result": info,
                    "elapsed_ms": round((time.monotonic() - started) * 1000),
                }
            )

        except Exception as exc:
            send({"event": "failed", "error": tracing._safe_message(exc), "kind": type(exc).__name__})
            raise


if __name__ == "__main__":
    try:
        worker()
    except Exception as exc:
        # Child failures are isolated. Only a short local error summary reaches the report.
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from exc
