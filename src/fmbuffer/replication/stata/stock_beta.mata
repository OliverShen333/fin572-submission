mata:
void stockbeta()
{
    real matrix D, ids, out, z, x, y, xx, b, inv
    real scalar i,k,p,n,df,sse,sst,r2,col
    D=st_data(.,tokens("permno retrf mktrf smb hml rmw cma ltrev rvar qmj bab"))
    ids=panelsetup(D,1)
    out=J(rows(ids),36,.)
    for(i=1;i<=rows(ids);i++) {
        out[i,1]=D[ids[i,1],1];col=2
        for(k=1;k<=5;k++) {
            p=(1,3,5,7,9)[k]
            z=D[|ids[i,1],2\ids[i,2],p+2|]
            z=select(z,rowmissing(z):==0);n=rows(z)
            out[i,col]=n
            if(n>p+1) {
                y=z[,1];x=(z[,2..p+1],J(n,1,1));xx=quadcross(x,x);inv=invsym(xx)
                b=inv*quadcross(x,y);df=n-(p+1-diag0cnt(inv))
                sse=quadcross(y-x*b,y-x*b);sst=quadcross(y:-mean(y),y:-mean(y))
                r2=1-(sse/df)/(sst/(n-1))
                out[i,col+1]=r2
                out[i,col+2..col+1+p]=b[1..p]'
            }
            col=col+2+p
        }
    }
    st_matrix("BETA",out)
}
end
