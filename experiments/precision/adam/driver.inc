using Model=GrokModel<float>;
// Loss evaluator runs only on sampled logits, independently of training.
double measure(Model &m,const std::vector<int>& y){
 double sum=0;
 int P=m.cfg.P;
#pragma omp parallel for reduction(+:sum) schedule(static)
 for(int i=0;i<int(y.size());i++){
  const float *z=m.Logits.data()+size_t(i)*P;
  double tail=0;
  for(int j=0;j<P;j++) if(j!=y[i]) tail+=std::exp(double(z[j])-double(z[y[i]]));
  sum+=std::log1p(tail);
 }
 return sum/y.size();
}
void run(Model &m,Dataset &ds,const char* label,int last){
 for(int i=m.t_step;i<=last;i++){
  auto tr=m.forward(ds.tr_tok.data(),ds.tr_y.data(),ds.B_tr,true);
  bool log=i%10==0 || i==last;
  double tl=0,res=0;int zeros=0;
  if(log){
   tl=measure(m,ds.tr_y);
   for(int b=0;b<ds.B_tr;b++){
    float *d=m.dLogits.data()+size_t(b)*m.cfg.P;
    zeros+=d[ds.tr_y[b]]==0;
    double sum=0;for(int j=0;j<m.cfg.P;j++)sum+=d[j];
    res+=std::abs(sum);
   }
  }
  if(i<last)m.backward(ds.tr_tok.data(),ds.B_tr);
  if(log){
   auto va=m.forward(ds.va_tok.data(),ds.va_y.data(),ds.B_va,false);
   printf("%s,%d,%.15g,%.15g,%.15g,%.15g,%d,%.15g,%.15g,%.15g\n",label,i,tl,measure(m,ds.va_y),tr.second,va.second,zeros,res,double(tr.first),double(va.first));
   fflush(stdout);
  }
  if(i<last)m.adamw_step();
 }
}
int main(){
 Config cfg;
 auto ds=make_dataset(cfg);
 Model m(cfg,false,nullptr);
 m.init_from_bf16_vec(make_bf16_init(cfg));
 puts("arm,step,train_ce,val_ce,train_acc,val_acc,zero_targets,sum_abs_row_residual,original_train_ce,original_val_ce");
 run(m,ds,"shared",1400);
 std::ofstream out("checkpoint.bin",std::ios::binary);
 for(auto vec:{&m.params,&m.m1,&m.m2})out.write((char*)vec->data(),vec->size()*sizeof(float));
 out.close();
 Model alt=m;
 run(m,ds,"standard",3000);
 balance=true;
 run(alt,ds,"balanced",3000);
}
