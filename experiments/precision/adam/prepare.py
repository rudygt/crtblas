from pathlib import Path
s=Path('fp128_grokking.cpp').read_text()
s=s[:s.index('int main(')]
i=s.index('    // Transpose B')
j=s.index('    std::vector<float> At;',i)
s=s[:i]+'''    // Keep k ascending for each dot; vectorize independent columns only.
    std::vector<float> Bk;
    if (tb) {
        Bk.resize(size_t(K)*N);
#pragma omp parallel for schedule(static)
        for(int k=0;k<K;k++) for(int n=0;n<N;n++) Bk[size_t(k)*N+n]=Bp[size_t(n)*ldb+k];
        Bp=Bk.data(); ldb=N;
    }
'''+s[j:]
i=s.index('        for (int n = 0; n < N; ++n) {',s.index('float *crow'))
j=s.index('\n    }\n}',i)
s=s[:i]+'''        for(int n=0;n<N;n+=64) {
            alignas(64) float acc[64]={};
            int width=std::min(64,N-n);
            if(width==64) {
                for(int k=0;k<K;k++) {
                    const float *br=Bp+size_t(k)*ldb+n;
#pragma omp simd
                    for(int t=0;t<64;t++) acc[t]+=arow[k]*br[t];
                }
            } else {
                for(int k=0;k<K;k++) {
                    const float *br=Bp+size_t(k)*ldb+n;
#pragma omp simd
                    for(int t=0;t<width;t++) acc[t]+=arow[k]*br[t];
                }
            }
            std::memcpy(crow+n,acc,width*sizeof(float));
        }'''+s[j:]
s=s.replace('struct Config {','static bool balance=false;\nstruct Config {')
needle='''                    dl[c] = quant((prob - (c == y[b] ? T(1) : T(0))) * invB);
                }'''
assert s.count(needle)==1
s=s.replace(needle,needle+'''
                if (balance && best==y[b]) {
                    T other=0;
                    for(int c=0;c<P;c++) if(c!=y[b]) other+=dl[c];
                    dl[y[b]]=-other;
                }''')
Path('experiment.cpp').write_text(s+Path('driver.inc').read_text())
