"""Exact vacuum conversion in the finite-part convention log r, M=1."""
import sympy as s
p,L,z=s.symbols('p L z')
I=[p*(p-1)-6,-4*p*(p-1)+2*p+18,4*p*(p-1)-4*p-12]
def act(i,j,a):
    return sum(s.diff(I[i],p,k).subs(p,j)*s.diff(a,L,k)/s.factorial(k) for k in range(3))
A={}
for j in range(5,-3,-1):
    a,b=s.symbols('a b')
    R=int(j==5)+sum(act(i,j+i,A.get(j+i,0)) for i in [1,2])+act(0,j,a+b*L)
    eq=s.Poly(R,L).all_coeffs()
    if j in [3,-2]:eq.append(a)
    A[j]=s.expand((a+b*L).subs(s.solve(eq,(a,b),dict=True)[0]))
def dar(A):
    y=sum(v*z**(-j) for j,v in A.items())
    out=y+(1-2*z)*(-z*z*y.diff(z)+z*y.diff(L)+3*z*z*y/(2+3*z))/2
    return s.series(out,z,0,3).removeO().expand()
B=dar(A);D0=dar({3:1}).coeff(z,2)
S2=B.coeff(z,-3).subs(L,0);D2=B.coeff(z,2).subs(L,0)
shift=D2-D0*S2
rw=s.Rational(4384,75)-s.Rational(128,5)*s.log(2)
ax= -rw/4
pol=-(rw+shift)/6
if __name__=='__main__':
    print('RW',A,'Darboux',B,'D0,S2,D2,shift',D0,S2,D2,shift)
    print('axial',ax,float(ax),'polar',pol,float(pol))
