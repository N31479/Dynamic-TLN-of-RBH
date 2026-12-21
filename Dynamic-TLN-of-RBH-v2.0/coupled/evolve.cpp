#include <complex>
#include <vector>
#include <algorithm>
#include <cmath>
using Z=std::complex<double>;
using Vec=std::vector<double>;
// Four fields at each point, indexed by readout then incident channel.
extern "C" void pulse(int N,int L,int obs,double dt,double dx,double *W,double *pulse,double *signal){
 Vec a(4*N),b(4*N),c(4*N);
 for(int i=0;i<N;i++)a[4*i]=a[4*i+3]=pulse[i];
 double s=dt*dt/(dx*dx),u=dt*dt,bc=(dt-dx)/(dt+dx);
 b=a;
 for(int l=0;l<L;l++){
  for(int i=4;i<4*N-4;i+=4)for(int j=0;j<4;j++){
    int k=i+j;
    double acc=s*(b[k+4]+b[k-4]-2*b[k])-u*(W[i+(j&2)]*b[i+(j&1)]+W[i+(j&2)+1]*b[i+(j&1)+2]);
    c[k]=2*b[k]-a[k]+(l?acc:acc*0.5);
  }
  for(int j=0;j<4;j++){
   int k=4*(N-1)+j;
   c[j]=b[j+4]+bc*(c[j+4]-b[j]); c[k]=b[k-4]+bc*(c[k-4]-b[k]);
   signal[4*l+j]=c[4*obs+j];
  }
  a.swap(b); b.swap(c);
 }
}
// Logarithmic r-r_h grid. State is (U, dU/dr_*), one column at a time.
inline void rhs(double *z,double w2,Z *v,Z *k){
 k[0]=z[0]*v[2];k[1]=z[0]*v[3];
 k[2]=(z[1]-z[0]*w2)*v[0]+z[2]*v[1];
 k[3]=z[2]*v[0]+(z[3]-z[0]*w2)*v[1];
}
extern "C" void scatter(int N,int n,double *w,double *z,Z *y){
 for(int f=0;f<n;f++)for(int col=0;col<2;col++){
 Z *v=y+8*f+4*col,a[4],b[4],c[4],d[4],t[4];
 for(int i=0;i<N;i++){
   double *p=z+12*i;double w2=w[f]*w[f];
   rhs(p,w2,v,a);for(int j=0;j<4;j++)t[j]=v[j]+a[j]*.5;
   rhs(p+4,w2,t,b);for(int j=0;j<4;j++)t[j]=v[j]+b[j]*.5;
   rhs(p+4,w2,t,c);for(int j=0;j<4;j++)t[j]=v[j]+c[j];
   rhs(p+8,w2,t,d);for(int j=0;j<4;j++)v[j]+=(a[j]+2.*(b[j]+c[j])+d[j])/6.;
 }
 }
}
