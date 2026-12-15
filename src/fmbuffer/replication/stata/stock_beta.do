version 18
clear all
set more off
set type double
set matsize 11000
args yr
do $folder/stock_beta.mata
local factorlist mktrf smb hml rmw cma ltrev rvar qmj bab
local pyear=`yr'-1
use $folder/daily_`yr'.dta, clear
if `yr'>1963 {
 append using $folder/daily_`pyear'.dta
}
gen monthindex=(floor(yyyymm/100)-1900)*12+mod(yyyymm,100)
tempfile daily
save `daily'
forvalues m=1/12 {
 local ym=`yr'*100+`m'
 if `ym'<196310 continue
 use `daily', clear
 local t=(`yr'-1900)*12+`m'
 keep if inrange(monthindex,`t'-3,`t'-1)
 sort permno yyyymmdd
 mata: stockbeta()
 clear
 local names permno
 forvalues k=1/5 {
   local names `names' N`k' R2_v`k'
   local p=2*`k'-1
   forvalues j=1/`p' {
      local f: word `j' of `factorlist'
      local names `names' b`k'_`f'
   }
 }
 matrix colnames BETA=`names'
 svmat double BETA, names(col)
 * statsby saves estimates as float by default in the authors' program.
 recast float b* R2_v*, force
 gen long yyyymm=`ym'
 compress
 save $folder/beta_`ym'.dta, replace
}
display "STOCK_BETA_COMPLETE"
