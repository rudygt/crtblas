#include <cstdlib>
#include "crtblas.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <cassert>
#include <type_traits>
using Q=__float128;
template<class T> void run(crtblas_ctx_t*ctx,int k){
 T d=std::ldexp(1.,-k);
 T a[4]={1,1-d,1,1+d},b[6]={1,1-d,-d,1,1+d,d},c[6]={};
 if constexpr(std::is_same_v<T,double>){
  auto rc=crtblas_dgemm(ctx,CRTBLAS_ROW_MAJOR,CRTBLAS_TRANS,CRTBLAS_NO_TRANS,2,3,2,1,a,2,b,3,0,c,3,nullptr);
  assert(rc==CRTBLAS_OK);
 }else{
  crtblas_f128_t aq[4],bq[6],cq[6]={},one{0,0x3fff000000000000ull};
  memcpy(aq,a,sizeof(a)); memcpy(bq,b,sizeof(b));
  auto rc=crtblas_qgemm(ctx,CRTBLAS_ROW_MAJOR,CRTBLAS_TRANS,CRTBLAS_NO_TRANS,2,3,2,one,aq,2,bq,3,{},cq,3,nullptr);
  assert(rc==CRTBLAS_OK);
  memcpy(c,cq,sizeof(c));
 }
 const char* type=sizeof(T)==8?"FP64":"FP128";
 T pivot=c[4]-c[3]*c[1]/c[0];
 assert(c[0]==2&&c[1]==2&&c[3]==2&&c[2]==0&&c[5]==2*d*d);
 if(pivot<=0){printf("%s,%d,0,singular,,\n",type,k);return;}
 T w1=(c[5]-c[3]*c[2]/c[0])/pivot,w0=(c[2]-c[1]*w1)/c[0];
 assert(w0==-1 && w1==1);
 printf("%s,%d,%.15g,solved,%.17g,%.17g\n",type,k,double(pivot),double(w0),double(w1));
}
int main(){
 auto c=crtblas_create(std::getenv("DEVICE") ? std::getenv("DEVICE") : "4070");assert(c);
 fprintf(stderr,"%s\n",crtblas_device_info(c)->name);
 crtblas_set_accuracy(c,CRTBLAS_ACCURACY_STRICT);
 puts("precision,k,pivot,status,w0,w1");
 for(int k:{20,25,26,27,30,40,50,52}){run<double>(c,k);run<Q>(c,k);}
 crtblas_destroy(c);
}
