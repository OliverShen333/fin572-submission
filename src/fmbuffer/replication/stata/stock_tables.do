version 18
clear all
set more off
set type double
local factors mktrf smb hml rmw cma ltrev rvar qmj bab
use $folder/factors_monthly.dta, clear
gen monthindex=(floor(yyyymm/100)-1900)*12+mod(yyyymm,100)
tsset monthindex
foreach f of local factors {
 gen Lf_`f'=L.`f'
}
tempfile ff betas complete
save `ff'
use $folder/betas.dta, clear
isid permno yyyymm
save `betas'
use $folder/monthly.dta, clear
xtset permno monthindex
gen Lexchcd=L.exchcd
merge m:1 yyyymm using `ff', keep(1 3) nogen
gen retrf=ret-rf
merge 1:1 permno yyyymm using `betas', keep(3) nogen
* The authors' statsby program stores its estimates in single precision, so the rounding is forced explicitly here.
recast float b* R2_v*, force
forvalues k=1/5 {
 gen sret`k'=0
 gen Lsret`k'=0
 local p=2*`k'-1
 forvalues j=1/`p' {
   local f: word `j' of `factors'
   replace sret`k'=sret`k'+b`k'_`f'*`f'
   replace Lsret`k'=Lsret`k'+b`k'_`f'*Lf_`f'
 }
 replace sret`k'=. if R2_v`k'<0 | missing(R2_v`k') | N1<21 | missing(N1) | missing(ret)
 replace Lsret`k'=. if missing(sret`k')
 drop b`k'_*
}
keep permno yyyymm ret retrf Lret me Lme exchcd Lexchcd sret* Lsret* R2_v* N*
save $folder/systematic_stocks.dta, replace
save `complete'

* Table 12 Panel A uses the authors' areg and statsby paths and reports the adjusted R-squared e(r2_a).
postfile pa int model str8 method double value N using $folder/panelA.dta, replace
areg retrf, absorb(yyyymm)
predict e, resid
forvalues k=1/5 {
 qui areg e sret`k', absorb(yyyymm) cluster(yyyymm)
 post pa (`k') ("Pooled") (e(r2_a)) (e(N))
 preserve
 statsby b=_b[sret`k'] N=e(N) r2=e(r2_a), by(yyyymm) clear: regress retrf sret`k'
 save $folder/panelA_monthly_`k'.dta, replace
 quietly summarize N
 local N=r(mean)
 quietly summarize r2
 post pa (`k') ("FMB") (r(mean)) (`N')
 restore
}
postclose pa
preserve
use $folder/panelA.dta, clear
export delimited using $folder/panelA.csv, replace
restore

* Table 12 Panel B has the six printed specifications, which are the authors' models 1, 2, 3, 6, 7 and 10.
keep yyyymm ret Lret sret5 Lsret5
rename sret5 sret
rename Lsret5 Lsret
keep if !missing(ret,Lret,sret,Lsret)
preserve
statsby _b, by(yyyymm) clear: regress Lret Lsret
tempfile lagres
save `lagres'
restore
merge m:1 yyyymm using `lagres', nogen
gen Lret_e=Lret-_b_cons-_b_Lsret*Lsret
drop _b*
gen ret_e=ret-sret
postfile pb int model str12 term double b t N r2 using $folder/panelB.dta, replace
forvalues j=1/6 {
 local dep=cond(`j'<=2,"ret",cond(`j'<=4,"sret","ret_e"))
 local rhs=cond(mod(`j',2)==1,"Lret","Lsret Lret_e")
 preserve
 statsby _b N=e(N) R2=e(r2_a), by(yyyymm) clear: regress `dep' `rhs'
 save $folder/panelB_monthly_`j'.dta, replace
 quietly summarize _eq2_N
 local nn=r(mean)
 quietly summarize _eq2_R2
 local r2=r(mean)
 foreach f of local rhs {
   quietly summarize _b_`f'
   post pb (`j') ("`f'") (r(mean)) (r(mean)/(r(sd)/sqrt(r(N)))) (`nn') (`r2')
 }
 restore
}
postclose pb
use $folder/panelB.dta, clear
export delimited using $folder/panelB.csv, replace

* IA Table A2 ranks stocks on NYSE breakpoints, using the lagged market capitalization and the lagged exchange.
* The same beta serves for ranking at t-1 and for holding at t. There is no volatility target and no rescaling of gross returns.
forvalues k=1/5 {
 use `complete', clear
 keep yyyymm Lme Lexchcd sret`k' Lsret`k'
 rename sret`k' sret
 rename Lsret`k' signal
 keep if !missing(Lme,Lexchcd,sret,signal) & Lme>0
 gen nyse_me=Lme if Lexchcd==1
 gen nyse_z=signal if Lexchcd==1
 bysort yyyymm: egen p50=pctile(nyse_me), p(50)
 bysort yyyymm: egen p30=pctile(nyse_z), p(30)
 bysort yyyymm: egen p70=pctile(nyse_z), p(70)
 gen Qme=1+(Lme>p50) if !missing(p50)
 gen Qz=1 if signal<=p30 & !missing(p30)
 replace Qz=2 if signal>p30 & signal<=p70 & !missing(p30,p70)
 replace Qz=3 if signal>p70 & !missing(p70)
 keep if !missing(Qme,Qz)
 gen weighted=Lme*sret
 collapse (sum) weighted Lme (count) n=sret, by(yyyymm Qme Qz)
 gen vwret=weighted/Lme
 save $folder/portfolios_`k'.dta, replace
 gen port=10*Qme+Qz
 keep yyyymm port vwret
 reshape wide vwret, i(yyyymm) j(port)
 gen smom=(vwret13+vwret23-vwret11-vwret21)/2
 gen model=`k'
 keep yyyymm smom model
 save $folder/smom_`k'.dta, replace
}
use $folder/industryreturns.dta if inrange(yyyymm,196307,202112) & industryid<=20, clear
xtset industryid dateindex
gen lag=L.mgindustryret
bysort yyyymm: egen median=median(lag)
gen Q=1 if lag<median & !missing(lag,median)
replace Q=2 if lag>median & !missing(lag,median)
keep if !missing(Q)
collapse (mean) mgindustryret, by(yyyymm Q)
reshape wide mgindustryret, i(yyyymm) j(Q)
gen imom=mgindustryret2-mgindustryret1
keep yyyymm imom
keep if inrange(yyyymm,196310,202112)
merge 1:1 yyyymm using $folder/fffactors_2021dec.dta, keep(1 3) nogen
tempfile imom
save `imom'
postfile a2 int model str20 regression double alpha t r2 N r2_raw using $folder/regressions.dta, replace
qui regress imom mktrf smb hml rmw cma umd
post a2 (0) ("imom_FF6") (_b[_cons]*100) (_b[_cons]/_se[_cons]) (e(r2_a)) (e(N)) (e(r2))
forvalues k=1/5 {
 use `imom', clear
 merge 1:1 yyyymm using $folder/smom_`k'.dta, keep(3) nogen
 save $folder/returns_`k'.dta, replace
 qui regress smom mktrf smb hml rmw cma
 post a2 (`k') ("smom_FF5") (_b[_cons]*100) (_b[_cons]/_se[_cons]) (e(r2_a)) (e(N)) (e(r2))
 qui regress smom mktrf smb hml rmw cma umd imom
 post a2 (`k') ("smom_FF6_imom") (_b[_cons]*100) (_b[_cons]/_se[_cons]) (e(r2_a)) (e(N)) (e(r2))
 qui regress imom mktrf smb hml rmw cma umd smom
 post a2 (`k') ("imom_FF6_smom") (_b[_cons]*100) (_b[_cons]/_se[_cons]) (e(r2_a)) (e(N)) (e(r2))
}
postclose a2
use $folder/regressions.dta, clear
export delimited using $folder/regressions.csv, replace
display "STOCK_TABLES_COMPLETE"
