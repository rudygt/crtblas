#define main saved_main
#include "options.cpp"
#undef main
int main(){
 Config cfg;
 auto ds=make_dataset(cfg);
 for (int i=0;i<4;i++){
    cfg.balance_fp32_from=(i&1)?1400:-1;
    cfg.project_fp32_from=(i&2)?1400:-1;
    GrokModel<float> m(cfg,false,nullptr);
    m.init_from_bf16_vec(make_bf16_init(cfg));
    std::ifstream in("checkpoint.bin",std::ios::binary);
    for(auto vec:{&m.params,&m.m1,&m.m2})in.read((char*)vec->data(),vec->size()*sizeof(float));
    if(!in || in.peek()!=EOF)return 2;
    m.t_step=1400;
    for(int j=0;j<10;j++){
        m.forward(ds.tr_tok.data(),ds.tr_y.data(),ds.B_tr,true);
        m.backward(ds.tr_tok.data(),ds.B_tr);
        m.adamw_step();
    }
    auto v=m.forward(ds.va_tok.data(),ds.va_y.data(),ds.B_va,false);
    printf("%.15g\n",double(v.first));
 }
}
