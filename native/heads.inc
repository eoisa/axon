// Called only in the isolated observer. RMS is measured before the output
// projection. Attention weights belong to a separate, unfused prefix replay.
namespace {
struct HeadReadings {
    float *out=nullptr;
    int32_t *info=nullptr;
    std::vector<int> counts, offsets;
    int pitch=0;
    std::vector<float> x;
    std::vector<uint16_t> half;

    void read(ggml_tensor *t,int layer,int source) {
        const int nhead=counts[layer];
        auto meta=info+layer*2;
        if(!nhead || !t->buffer || !t->data || !sample.has_rows(t->ne[1]) ||
           t->ne[0]<nhead || t->ne[0]>131072 || t->ne[0]%nhead ||
           t->ne[2]!=1 || t->ne[3]!=1 ||
           (t->type!=GGML_TYPE_F32 && t->type!=GGML_TYPE_F16 && t->type!=GGML_TYPE_BF16) ||
           t->nb[0]!=ggml_type_size(t->type)) return;
        // Ambiguous labels never count as a measurement.
        if(meta[0]) {meta[0]=-1;return;}
        const int d=int(t->ne[0]), width=d/nhead, n=int(t->ne[1]);
        x.resize(d);
        half.resize(d);
        for(int p=0;p<n;p++) {
            const size_t offset=p*t->nb[1];
            if(offset+d*t->nb[0]>ggml_nbytes(t))return;
            if(t->type==GGML_TYPE_F32) {
                ggml_backend_tensor_get(t,x.data(),offset,d*sizeof(float));
            } else {
                auto convert=ggml_get_type_traits(t->type)->to_float;
                if(!convert)return;
                ggml_backend_tensor_get(t,half.data(),offset,d*sizeof(uint16_t));
                convert(half.data(),x.data(),d);
            }
            float *row=out+size_t(sample.rows-n+p)*pitch+offsets[layer];
            for(int h=0;h<nhead;h++) {
                double sum=0;
                for(int j=0;j<width;j++) {
                    const double v=x[h*width+j];
                    sum+=v*v;
                }
                row[h]=float(std::sqrt(sum/width));
            }
        }
        meta[0]=width;
        meta[1]=source;
    }
};
HeadReadings heads;

struct WeightReadings {
    State *state=nullptr;
    float *out=nullptr;
    int layer=-1,n=0,queries=0,total=0,calls=0;
    void read(ggml_tensor *t) {
        ++calls;
        // ggml dimensions are [padded keys, queries, heads, batch].
        if(!t->buffer || !t->data || t->type!=GGML_TYPE_F32 ||
           t->nb[0]!=sizeof(float) || t->ne[0]<n || t->ne[2]!=total ||
           t->ne[3]!=1 || (t->ne[1]!=n && t->ne[1]!=1))return;
        int available=std::min(queries,int(t->ne[1]));
        for(int q=0;q<available;q++)for(int h=0;h<total;h++){
            const size_t offset=(t->ne[1]-available+q)*t->nb[1]+h*t->nb[2];
            if(offset+size_t(n)*sizeof(float)>ggml_nbytes(t))return;
            float *dst=out+((queries-available+q)*total+h)*n;
            ggml_backend_tensor_get(t,dst,offset,n*sizeof(float));
        }
    }
};
WeightReadings weights;
}

extern "C" int ax_heads(State *s,const int32_t *counts,float *out,size_t count,int32_t *info) {
    if(!s || !counts || !out || !info || !sample.output || sample.state!=s)return -1;
    heads.counts.assign(counts,counts+s->depth);
    heads.offsets.resize(s->depth);
    int pitch=0;
    for(int i=0;i<s->depth;++i) {
        if(counts[i]<0 || counts[i]>1024)return -1;
        heads.offsets[i]=pitch;
        pitch+=counts[i];
    }
    if(!pitch || count!=size_t(pitch)*sample.rows || count>2500000)return -1;
    std::fill_n(out,count,std::numeric_limits<float>::quiet_NaN());
    std::fill_n(info,2*s->depth,0);
    heads.out=out;
    heads.info=info;
    heads.pitch=pitch;
    return 0;
}

// Set before model loading, only in the auxiliary process. The primary
// trace and its verification continue to use normal kernel selection.
extern "C" void ax_unfused() {unfused_replay=true;}
extern "C" int ax_weights(State *s,int layer,int n,int queries,int total,float *out,size_t count) {
    if(!s || !unfused_replay || !out || layer<0 || layer>=s->depth ||
       n<1 || n>512 || queries<1 || queries>n || total<1 || total>1024 ||
       count!=size_t(n)*queries*total || count>2500000)return -1;
    std::fill_n(out,count,std::numeric_limits<float>::quiet_NaN());
    weights={s,out,layer,n,queries,total,0};
    return 0;
}
extern "C" int ax_weights_end() {
    int calls=weights.calls;
    weights={};
    return calls;
}
