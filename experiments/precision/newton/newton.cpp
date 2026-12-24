#include <initializer_list>
#include <cstdio>
#include <quadmath.h>
#include <cmath>
// Minimize 1/2 ||Xw-y||^2 from w=0. Columns [1,1] and [1-d,1+d].
// The exact minimizer is (-1,1). All inputs are exactly representable.
template<class T> void step(const char* type, int k){
 T d=std::ldexp(1.0,-k);
 T h00=0,h01=0,h11=0,b0=0,b1=0;
 for(int sign: {-1,1}){
    T y=T(sign)*d, x=1+y;
    h00+=1;h01+=x;h11+=x*x;
    b0+=y;b1+=x*y;
 }
 T pivot=h11-h01*h01/h00;
 if(pivot<=0){printf("%s,%d,0,singular,,\n",type,k);return;}
 T w1=(b1-h01*b0/h00)/pivot, w0=(b0-h01*w1)/h00;
 printf("%s,%d,%.15g,solved,%.17g,%.17g\n",type,k,double(pivot),double(w0),double(w1));
}
int main(){
 puts("precision,k,pivot,status,w0,w1");
 for(int k: {20,25,26,27,30,40,50,52}){
   step<double>("FP64",k);
   step<__float128>("FP128",k);
 }
}
