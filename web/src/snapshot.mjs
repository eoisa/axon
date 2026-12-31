// Both the Studio download and the optional CLI use the same allowlist.
// Never embed a job, a recipe, a source path or an entire model object.
const marker = '<script id="axon-layers" type="application/json">[]</script>'
function positive(x) {
  return Number.isSafeInteger(x) && x > 0
}

export function snapshot(job) {
  const { model: m, selected: s, signal, id, trials } = job
  const gains = s?.strengths ?? [s?.strength]
  const taper = job.direction_sets?.[s?.basis]?.gain_by_layer ?? null
  const edited = job.edited_layers ?? null
  if (
    !m ||
    !s ||
    !Array.isArray(trials) ||
    !trials.length ||
    !/^[0-9a-f]{12}$/.test(id) ||
    typeof id !== 'string' ||
    !/^[0-9a-f]{16}$/.test(m.id) ||
    typeof m.id !== 'string' ||
    ![m.arch, m.name, m.quant, m.format].every((x) => typeof x === 'string') ||
    !positive(m.layers) ||
    m.layers > 2048 ||
    !positive(m.width) ||
    !positive(m.bytes) ||
    !positive(s.number) ||
    !Array.isArray(s.layers) ||
    s.layers.length !== 2 ||
    !s.layers.every((i) => Number.isSafeInteger(i) && i >= 0 && i < m.layers - 1) ||
    s.layers[0] > s.layers[1] ||
    !Array.isArray(signal) ||
    signal.length !== m.layers - 1 ||
    !signal.every(Number.isFinite) ||
    !Array.isArray(gains) ||
    gains.length < 1 ||
    gains.length > 2 ||
    !gains.every(Number.isFinite)
  )
    throw Error('Expected an Axon report with a selected trial, layer range and measured signal.')
  if (
    (s.protection === 'selective' && !taper) ||
    (taper !== null &&
      (!Array.isArray(taper) ||
        taper.length !== signal.length ||
        !taper.every(
          (plane) =>
            Array.isArray(plane) &&
            [1, 2].includes(plane.length) &&
            plane.every(
              (row) =>
                Array.isArray(row) &&
                row.length === gains.length &&
                row.every((x) => Number.isFinite(x) && x >= 0 && x <= 1),
            ),
        ))) ||
    (edited !== null &&
      (!Array.isArray(edited) ||
        !edited.every((i) => Number.isSafeInteger(i) && i >= s.layers[0] && i <= s.layers[1])))
  )
    throw Error('Invalid layer strengths or edited blocks.')
  const { name, arch, layers, width, bytes, format, quant } = m
  return {
    id,
    model: { id: m.id, name, arch, layers, width, bytes, format, quant },
    signal,
    range: s.layers,
    number: s.number,
    trials: trials.length,
    gains,
    taper,
    edited,
    algorithm: job.balanced || s.choice_count ? 'Balanced' : s.basis ? 'Adaptive' : 'Classic',
  }
}

export function layerFile(template, jobs, reference) {
  const records = jobs.map(snapshot)
  if (!records.length || new Set(records.map((x) => x.id)).size !== records.length)
    throw Error('Choose one or more distinct runs.')
  if (reference !== undefined) {
    const { model, label, layers } = reference ?? {}
    const matched = records.filter((r) => r.model.id === model)
    if (!matched.length) throw Error('The comparison model must match a parent model ID in the reports.')
    if (
      typeof label !== 'string' ||
      !/^[\p{L}\p{N}][\p{L}\p{N} _.+\-]{0,11}$/u.test(label) ||
      label !== label.trim() ||
      matched.some((r) => r.algorithm.toLowerCase() === label.toLowerCase())
    )
      throw Error('Give the comparison a distinct short name (1 to 12 letters, numbers, spaces or ._+-).')
    if (
      !Array.isArray(layers) ||
      !layers.length ||
      !layers.every(
        (n, i) =>
          Number.isSafeInteger(n) &&
          n >= 0 &&
          (!i || n === layers[i - 1] + 1) &&
          matched.every((r) => n < r.model.layers - 1),
      )
    )
      throw Error('Supply consecutive block numbers in ascending order, excluding the reserved block.')
    for (const run of matched) run.reference = { label, layers }
  }
  if (template.split(marker).length !== 2) throw Error('Invalid 3D viewer template. Rebuild the web app.')
  const data = JSON.stringify(records).replaceAll('<', '\\u003c')
  return template.replace(marker, () => marker.replace('[]', () => data))
}
