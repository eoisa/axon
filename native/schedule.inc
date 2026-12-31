// Read metadata from the scheduler without splitting graph ranges or reading activations.
// Each graph gets its own densely numbered IDs. No pointers leave this process.
namespace {
struct GraphNode {
    int64_t dims[4];
    uint64_t stride[4], offset;
    int32_t src[10], view, order, flags;
    char name[64], op[64], type[24], buffer[64];
};
static_assert(GGML_MAX_SRC==10 && GGML_MAX_DIMS==4 && GGML_MAX_NAME==64);
std::unordered_map<const ggml_tensor *,int> node_ids;
std::vector<GraphNode> graph_nodes;
int ordinal=-1;
std::vector<const ggml_tensor *> snapshot_nodes;
// Assign IDs on discovery and walk dependencies iteratively. Even very deep
// view chains require no recursion on the scheduler's stack.
int node_id(const ggml_tensor *t) {
    if (!t) return -1;
    auto it=node_ids.find(t);
    if(it!=node_ids.end())return it->second;
    if(snapshot_nodes.size()>=32000)return -2;
    const int id=int(snapshot_nodes.size());
    node_ids[t]=id;
    snapshot_nodes.push_back(t);
    return id;
}
void append_node(const ggml_tensor *t) {
    GraphNode item{};
    std::copy_n(t->ne,4,item.dims);
    std::copy_n(t->nb,4,item.stride);
    item.offset=t->view_offs;
    item.order=-1;
    item.flags=t->flags;
    std::snprintf(item.name,sizeof(item.name),"%s",t->name);
    std::snprintf(item.op,sizeof(item.op),"%s",ggml_op_desc(t));
    std::snprintf(item.type,sizeof(item.type),"%s",ggml_type_name(t->type));
    if(t->buffer)std::snprintf(item.buffer,sizeof(item.buffer),"%s",ggml_backend_buffer_name(t->buffer));
    for(int k=0;k<GGML_MAX_SRC;k++)item.src[k]=node_id(t->src[k]);
    item.view=node_id(t->view_src);
    graph_nodes.push_back(item);
}
}
// Make a fresh list from scheduler callbacks on every prediction. Deduplicate only
// when both the execution order and all metadata in the reachable graph still match.
namespace {
std::vector<const ggml_tensor *> scheduled_now, scheduled_last;
std::vector<ggml_tensor> metadata;
bool prepared=false, matched=false;

bool graph_tap(ggml_tensor *t, bool ask) {
    if (ask && ordinal>=0) scheduled_now.push_back(t);
    return false;
}

bool still_same() {
    // node_id inserts the parent before any new sources. After validating the current
    // schedule, each pointer below was either scheduled or reached through a source or
    // view of an earlier tensor with validated pointers. No old tensor values are read.
    if (scheduled_now.empty() || scheduled_last!=scheduled_now ||
        metadata.empty() || metadata.size()!=graph_nodes.size()) return false;
    for (size_t j=0; j<metadata.size(); ++j) {
        const auto *t=snapshot_nodes[j];
        if (std::memcmp(t, &metadata[j], sizeof(ggml_tensor))) return false;
        if (t->buffer && std::strcmp(graph_nodes[j].buffer, ggml_backend_buffer_name(t->buffer))) return false;
    }
    return true;
}

void materialize() {
    if (prepared) return;
    prepared=true;
    matched=still_same();
    if (matched) {
        ordinal=int(scheduled_now.size());
        return;
    }
    node_ids.clear();
    graph_nodes.clear();
    snapshot_nodes.clear();
    ordinal=0;
    for (const auto *t:scheduled_now) {
        int id=node_id(t);
        while (graph_nodes.size()<snapshot_nodes.size()) {
            append_node(snapshot_nodes[graph_nodes.size()]);
        }
        if (id>=0) graph_nodes[id].order=ordinal;
        ++ordinal;
    }
    scheduled_last=scheduled_now;
    metadata.resize(graph_nodes.size());
    for (size_t j=0; j<snapshot_nodes.size(); ++j) {
        std::memcpy(&metadata[j],snapshot_nodes[j],sizeof(ggml_tensor));
    }
}
}
extern "C" int ax_graph_begin(){
    scheduled_now.clear(); ordinal=0; prepared=false; matched=false;
    return sizeof(GraphNode);
}
extern "C" bool ax_graph_same(){
    materialize();
    return matched;
}
extern "C" const GraphNode *ax_graph_end(int *n,int *scheduled){
    materialize();
    *n=int(graph_nodes.size());
    *scheduled=ordinal;
    ordinal=-1;
    return graph_nodes.data();
}
