from pathlib import Path
src=Path('experiment.cpp').read_text()
src=src[:src.index('int main()')]
needle='if(i<last)m.adamw_step();'
assert src.count(needle)==1
src=src.replace(needle,'''if (i<last) {
    // Orthogonally project each output row's gradient onto the zero-sum subspace
    // before either Adam moment sees it. No change to gradients of hidden layers.
    for (int j=0;j<m.cfg.D;j++){
        float *g=m.grads.data()+m.oWU+size_t(j)*m.cfg.P;
        float sum=0;
        for(int k=0;k<m.cfg.P;k++)sum+=g[k];
        float mean=sum/m.cfg.P;
        for(int k=0;k<m.cfg.P;k++)g[k]-=mean;
    }
    m.adamw_step();
  }''')
src+='''
int main(){
 Config cfg;
 auto ds=make_dataset(cfg);
 Model m(cfg,false,nullptr);
 m.init_from_bf16_vec(make_bf16_init(cfg));
 std::ifstream in("checkpoint.bin",std::ios::binary);
 for(auto vec:{&m.params,&m.m1,&m.m2})in.read((char*)vec->data(),vec->size()*sizeof(float));
 if(!in || in.peek()!=EOF)return 2;
 m.t_step=1400;
 Model alt=m;
 puts("arm,step,train_ce,val_ce,train_acc,val_acc,zero_targets,sum_abs_row_residual,original_train_ce,original_val_ce");
 run(m,ds,"projected",3000);
 balance=true;
 run(alt,ds,"both",3000);
}
'''
Path('projection.cpp').write_text(src)
