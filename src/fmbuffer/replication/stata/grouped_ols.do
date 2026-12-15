* Grouped least squares with group intercepts and slopes. It stands in for the community command reghdfe,
* which is not available in the sandbox. Table 7 needs only the adjusted R-squared and the rank.
mata:
void b2ols(string scalar yv, string scalar xv, string scalar gv) {
 real matrix X, Z, I, info, XX
 real colvector y,g,ix,b,yy
 real scalar i,ss,n,k,tt
 y=st_data(.,yv); X=st_data(.,tokens(xv)),J(rows(y),1,1)
 g=st_data(.,gv); ix=order(g,1); X=X[ix,.]; y=y[ix]; g=g[ix]
 info=panelsetup(g,1); ss=0; k=0; n=rows(y)
 for(i=1;i<=rows(info);i++) {
 Z=panelsubmatrix(X,i,info); yy=panelsubmatrix(y,i,info)
 XX=quadcross(Z,Z); b=invsym(XX)*quadcross(Z,yy)
 ss=ss+quadcross(yy-Z*b,yy-Z*b); k=k+rank(XX)
 }
 tt=quadcross(y:-mean(y),y:-mean(y))
 st_numscalar("b2r2",1-(ss/(n-k))/(tt/(n-1)))
 st_numscalar("b2N",n); st_numscalar("b2k",k)
}
end
program define reghdfe, eclass
 syntax varlist, absorb(string) [resid]
 gettoken dep rhs : varlist
 local grp = substr("`absorb'",3,strpos("`absorb'","#")-3)
 mata: b2ols("`dep'","`rhs'","`grp'")
 ereturn scalar r2_a=b2r2
 ereturn scalar N=b2N
 ereturn scalar df_a=b2k
end
