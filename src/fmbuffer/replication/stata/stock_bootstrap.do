version 18
clear all
set more off
set type float
set maxvar 5000
args group
do $folder/stock_decompose.mata
use $folder/monthly.dta, clear
keep if inrange(yyyymm,196307,202112) & !missing(ret,Lret)
keep permno yyyymm monthindex ret Lret
replace ret=100*ret
replace Lret=100*Lret
tempfile returns stocks
save `returns'
keep permno
duplicates drop
save `stocks'
local first=(`group'-1)*10+1
local last=`group'*10
local nstocks=2000
postfile results int bs double autocov crosscov autocov_ret crosscov_ret mom sd_mom n using $folder/group_`group'.dta, replace
forvalues bs=`first'/`last' {
 set seed `=$seed*1000+`bs''
 use `stocks', clear
 gen e=runiform()
 sort e
 keep if _n<=`nstocks'
 gen long permno2=_n
 drop e
 merge 1:m permno using `returns', keep(3) nogen
 drop permno yyyymm
 rename permno2 permno
 reshape wide ret Lret, i(monthindex) j(permno)
 bsample
 order monthindex ret* Lret*
 unab rets: ret*
 unab lags: Lret*
 mata: decompose()
 matrix colnames RESULT=autocov crosscov autocov_ret crosscov_ret mom sd_mom n
 post results (`bs') (RESULT[1,1]) (RESULT[1,2]) (RESULT[1,3]) (RESULT[1,4]) (RESULT[1,5]) (RESULT[1,6]) (RESULT[1,7])
}
postclose results
display "STOCK_BOOTSTRAP_COMPLETE"
