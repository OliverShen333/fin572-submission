mata:
void decompose()
{
 real matrix A,B,M,n,sx,sy,c,vx,vy,W,Q,AA,BB
 real colvector d,nd,no,nn,TR,OFF,mom,no2
 real rowvector cnt,sa,sb,sda,sdb,r
 A=st_data(.,tokens(st_local("rets")));B=st_data(.,tokens(st_local("lags")))
 M=A:<.;AA=editmissing(A,0);BB=editmissing(B,0)
 cnt=colsum(M);sa=colsum(AA);sb=colsum(BB)
 sda=sqrt((colsum(AA:^2)-sa:^2:/cnt):/(cnt:-1))
 sdb=sqrt((colsum(BB:^2)-sb:^2:/cnt):/(cnt:-1))
 n=quadcross(M,M);sx=quadcross(AA,M);sy=quadcross(M,BB)
 c=quadcross(AA,BB)-sx:*sy:/n
 vx=quadcross(AA:^2,M)-sx:^2:/n
 vy=quadcross(M,BB:^2)-sy:^2:/n
 W=(c:/sqrt(vx:*vy)):*(sda'*sdb)
 W=editmissing(W,.);Q=(W:<.);W=editmissing(W,0)
 nd=M*diagonal(Q);TR=M*diagonal(W)
 OFF=rowsum((M*W):*M)-TR;no=rowsum((M*Q):*M)-nd
 no2=(1:+sqrt(1:+4:*no)):/2;nn=rowsum(M)
 mom=(rowsum(AA:*BB)-(rowsum(BB):/nn):*rowsum(AA)):/nn
 r=(mean(TR:/nd),mean(OFF:/no),mean(TR:*(nd:-1):/(nd:^2)),mean(-OFF:/(no2:^2)),mean(mom),sqrt(variance(mom)),mean(nn))
 st_matrix("RESULT",r)
}
end
