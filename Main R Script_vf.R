#MAIN R SCRIPT BUT WITH CHANGES IN THE TRAIN/TEST SPLITS. This one is the one used for the qmd.

#Loading libraries
library(forecast)   # auto.arima, forecast(), accuracy(), checkresiduals()
library(tseries)    # jarque.bera.test()
library(ggplot2)
library(zoo)
library(moments)

#setup
df <- read.csv("/RRSFS.csv", na.strings = "NA")
df$observation_date <- as.Date(df$observation_date)

sum(is.na(df$RRSFS))  # one gap: Oct 2025 (delayed Census release)

# linear interpolation for the single missing month
# missing-data step (Module 1.4)
df$RRSFS <- na.approx(df$RRSFS)

data_ts <- ts(df$RRSFS, start = c(1992, 1), frequency = 12)

#inspecting the data
head(data_ts)
summary(data_ts)
plot(data_ts, main = "RRSFS", ylab = "USD (constant as per FRED)")
#The series shows a clear upward trend, the sharp COVID-era drop and rebound in 2020, 
#and a visible flattening from 2021 through 2023. Recall that at that time, 
#the high inflation could have hindered consumption. There is no obvious remaining seasonal pattern, 
#as expected for a seasonally adjusted series.

#key descriptive stats
mean(data_ts, na.rm = TRUE)
sd(data_ts, na.rm = TRUE)
skewness(data_ts, na.rm = TRUE)
kurtosis(data_ts, na.rm = TRUE) #3 is normal
jarque.bera.test(data_ts)

#Properties of the time series
par(mfrow = c(1,2)) # splits the plotting window into a 1-row by 2-column grid / to display 2 charts side by side
acf(data_ts, lag.max = 36, main = "ACF")
pacf(data_ts, lag.max = 36, main = "PACF")
#ACF decays very slowly, classic visual for a time-series. At lag 0, autocorrelation is 1 (which is always true)
#even at subsequent lags, autocorr remains quite high // note: blue lines are the 95% ci
#PACF shows that the first lag captures most of the direct relationship in the series
#while the remaining lags contribute relatively little additional explanatory power
#Main message: ACF Gradual decay, PACF	Cuts off after lag 1 -> Possible model:	AR(1)
#the PACF suggests that the first autoregressive lag is particularly important here

#Formal tests
adf.test(data_ts)
kpss.test(data_ts)
#adf: fail to reject the null of non-stationary / not enough evidence to conclude that RRSFS is stationary
#kpss: reject the null of stationary 
#both tests support treating the series as non-stationary
#with non-stationary, the very strong first-order autoregressive relationship could be driven by the underlying trend

#CAN THE SERIES BE MADE STATIONARY?

##convert the series to first-order differences
d_data_ts <- diff(data_ts)
plot(d_data_ts, main = "diff RRSFS", ylab = "USD (constant as per FRED)")
#no clear trend. Some abrubpt spikes/tanks corresponding to downturns and rebounds
par(mfrow = c(1,2)) # splits the plotting window into a 1-row by 2-column grid / to display 2 charts side by side
acf(d_data_ts, lag.max = 36, main = "ACF")
pacf(d_data_ts, lag.max = 36, main = "PACF")
#ACF shows no clear trend in the autocorrelations
#PACF shows no clear trend either

##running some tests
adf.test(d_data_ts) #reject the null of non-stationary / so the series is stationary
kpss.test(d_data_ts) #fail to reject the null of stationary / so the series is indeed stationary
#both tests agree, there is strong evidence that one order of differencing is sufficient. 
#The MONTHLY CHANGE in real retail sales is STATIONARY
#for the model, this lets me establish d = 1 / where d is the number of nonseasonal differences needed for stationarity
#ARIMA(p, 1, q)

##logged first-order differences / a % change might be smoother in the variance than a dollar figure
par(mfrow = c(1,1))
ln_data_ts <- log(data_ts)
plot(ln_data_ts, main = "ln of RRSFS", ylab = "ln(RRSFS")
adf.test(ln_data_ts) #similar as the original series, fail to reject the null of non-stationary
kpss.test(ln_data_ts) #ibid, reject the null of non-stationary

###since the logged series is non-stationary, I will take the first-order difference
d_ln_data_ts <- diff(ln_data_ts)
plot(d_ln_data_ts, main = "First Difference of ln of RRSFS", ylab = "Monthly Log Change")
#plot is looking good! Carry on with ACF and PACF
par(mfrow = c(1,2))
acf(d_ln_data_ts, lag.max = 36, main = "ACF") #Autocorrelations fall after lag 0. There are a couple that surpass the 95% CI, but don't appear major
pacf(d_ln_data_ts, lag.max = 36, main = "PACF") #Spikes in lags 1, 10, 29 (spikes as in exceeding the 95% CI). These all could be white-noise.
adf.test(d_ln_data_ts) #reject the null / confirming series is stationary
kpss.test(d_ln_data_ts) #fail to reject the null / confirming series is stationary
#again, both tests confirm the data is stationary (as expected given first-order differencing in the untransformed series)
##ARIMA(p, 1, q)
##bc this is a macro variable, I will give the log model preference over the rest.

Box.test(d_ln_data_ts,
         lag = 24,
         type = "Ljung-Box")
# NEW -- the train/test split moves here, before any model selection or
# residual work, so nothing about the definitive model can be
# informed by the Nov 2024-Oct 2026 holdout. Everything from here through
# the lag-hunting work now runs on data_train only, and only the final
# production forecast at the very end uses the full series
data_train <- window(ln_data_ts, end = c(2024, 10))
data_test  <- window(ln_data_ts, start = c(2024, 11))
length(data_train)
length(data_test)  #24

#model selection - finally!
#Given what we know about our logged, first-differenced time-series data, four candidate models:
#ARIMA(2,1,0)	Investigates the lag-2 PACF relationship.
#ARIMA(0,1,2)	Investigates the lag-2 ACF relationship.
#ARIMA(2,1,2)	Allows both AR and MA dynamics up to lag 2.
#ARIMA(1,1,1)	A more parsimonious benchmark.
#the key here now is to compare the models.
model_1 <- Arima(data_train, order = c(2,1,0)) #using d = 1 takes care of first-order differencing
model_2 <- Arima(data_train, order = c(0,1,2))
model_3 <- Arima(data_train, order = c(2,1,2))
model_4 <- Arima(data_train, order = c(1,1,1))

##comparing information criteria
AIC(model_1, model_2, model_3, model_4)
BIC(model_1, model_2, model_3, model_4)
#model_2 has the lowest AIC and BIC (lower is better in this case)

##examining the residuals
checkresiduals(model_2)
#from the top chart - Residuals seem to fluctuate randomly around zero. Big spikes in recession years, but expected given the underlying data.
##The huge residuals from the COVID shock times are concerning.
###Will have to treat the COVID shock to prevent it from distorting the coefficient estimates
#from bottom left chart - All but a couple of residuals are inside the 95% CI (at around lag 10-11 [these one especially problematic] and 33-34)
#from bottom right chart - Few extreme values in the tales (the 2001 and 2020 residuals), making it a bit heavier tailed than the normal curve laid on it.
#Key takeway - lag 10 is very problematic. So there is an issue with the residuals

#Let's test whether model_2 residual's are white noise (likely not given what we just saw in the checkresiduals chart)
residuals_model <- residuals(model_2)
Box.test(residuals_model, lag = 24, type = "Ljung-Box", fitdf = 2) #fitdf = 2 subtracts the two estimated MA parameters when calculating the test's DoF
#this is a test of NO RESIDUAL CORRELATION / null = data are independently distributed (no autocorrelation) | alternative = there is autocorrelation
#fail to reject at the 5%. Because of the lag spikes that exceed the 95% ci (from below) more work is needed before selecting a model
checkresiduals(model_2) #Again, lag 10 seems problematic, despite failing to reject the null of no autocorrelation

##digging deeper into the residual work
###Including all lags dilutes the test. Running the box test all the way until lag 10.
Box.test(residuals_model, lag = 10, type = "Ljung-Box", fitdf = 2) #reject at the 5% / there is residual correlation through lag 10
acf_vals <- acf(residuals_model, lag.max = 24, plot = FALSE)
acf_vals$acf[11]  # lag 10 is the 11th element (first is lag 0) #0.182 - confirms that this is outside the 95% ci.
###With these formal tests, ARIMA(0,1,2) is not adequate because there the autocorrelation at lag 10 remains unexaplained by the model.

###Could this be COVID related?
#can look at the time-series plot of the residuals, or be more careful by requesting each value specifically
#which months had the largest residuals (negative and positive)
resid_df <- data.frame(
  year = floor(time(residuals_model)),
  month = cycle(residuals_model),
  resid = as.numeric(residuals_model)
)
resid_df[order(-abs(resid_df$resid)), ][1:10, ]
#March 2020 to July 2020 / April 2020 has the largest residual - this is the initial COVID shock
#March 2021 is also interesting - perhaps due to the stimulus checks - thiis is distinct from the COVID downturn shock. 
#Depending on how the initial covid_dummy performs, might be worth looking at the March 2021 and the rest of large residuals 

#Creating the covid_dummy = 1 from March 2020 to July 2020, inclusive
covid_dummy <- ts(rep(0, length(ln_data_ts)), start = start(ln_data_ts), frequency = 12)
window(covid_dummy, start = c(2020, 3), end = c(2020, 7)) <- 1
covid_dummy #checking that it worked
#splitting covid_dummy into train/test
covid_train <- window(covid_dummy, end = c(2024, 10))
covid_test  <- window(covid_dummy, start = c(2024, 11))

model_2_adj <- Arima(data_train, order = c(0,1,2), xreg = covid_train)
summary(model_2_adj)
#the covid dummy is significant (t stat = -5.17), the AIC improved to -2131.57 from -2109.83. Plus the log-likelihood went up and the sigmasq down

residuals_adj <- residuals(model_2_adj)
Box.test(residuals_adj, lag = 10, type = "Ljung-Box", fitdf = 2) #reject the null of no autocorrelation // there is autocorrelation. still
#the test-statistic became MORE signficiant after including the initial COVID dummy
acf(residuals_adj, lag.max = 24, plot = FALSE)$acf[11]
##Lag-10 ACF: 0.182 → 0.226 (larger, not smaller)
#CONCLUSION: it seems like the lag 10 is a structural feature of the series, not caused by a distortion like the COVID downturn
#however, given how that the dummy improved the overall model, i'll keep it.

###Modeling lag 10 explicitly ARIMA(0,1,10) [0 autoregressive terms, 1 first difference, up to 10 moving average lags (ma1 through ma10)]
model_3_adj <- Arima(data_train, order = c(0,1,10), xreg = covid_train,
                     fixed = c(NA, NA, 0, 0, 0, 0, 0, 0, 0, NA, NA)) #the last NA corresponds to the covid_dummy
# With this model, R estimates 4 parameters (the 4 NAs; the rest are fixed at 0).
# Slots 1 & 2 = MA(1) and MA(2), slot 10 = MA(10), and slot 11 = covid_dummy.
# This structure targets the remaining autocorrelation at lags 1, 2, and 10.
summary(model_3_adj) #the MA(10) coefficient is significant (t-stat = .2026/0.0439 = 4.61), and the AIC improved further (it got smaller or more negative)
residuals_3adj <- residuals(model_3_adj)
Box.test(residuals_3adj, lag = 10, type = "Ljung-Box", fitdf = 3) #fitdf = 3 because the model is specificallyestimating three MA parameters
#Despite the good addition of the MA(10), the evidence continues to reject the null of no autocorrelation (there is autocorrelation, still!)
acf(residuals_3adj, lag.max = 24, plot = FALSE)$acf[11] #notice how the lag10 is no longer a problem. Lag 10 ACF collapsed from 0.226 down to 0.022
#it is now back in the 95% ci
##so something else in lags 1-9 is still contributing to the residual autocorrelation. Setting some of those parameters at 0 might not have been a good assumption

###Which lags are contributing to the residual autocorrelation?
acf_resid3 <- acf(residuals_3adj, lag.max = 24, plot = FALSE)
acf_resid3$acf[2:11]  # lags 1 through 10, numeric 
plot(acf_resid3, main = "Residuals from model_3_adj")
#two lags have an ACF higher than +/- 0.095 bound -> lag 3 and lag 8. But these are nowhere near as large as what lag10 ACF was.

####testing the lags in isolation
# Test lag 3 in isolation
Box.test(residuals_3adj, lag = 3, type = "Ljung-Box", fitdf = 3)
# note that because lag = fitdf, the test is uninterpretable. Its included for completeness though.

# Test lag 8 in isolation  
Box.test(residuals_3adj, lag = 8, type = "Ljung-Box", fitdf = 3) # very significant, reject the null of no autocorrelation
#Lags 1-8 jointly still carry statistically signfiicant autocorrelation. It is not just lag 10, there is something between lags 3 and 8, though
#not as larger as lag 10 acf. Could be 3 and/or 8 given that both of those breach the 95% ci.

#### Option A: add MA(3)
model_4a <- Arima(data_train, order = c(0,1,10), xreg = covid_train,
                  fixed = c(NA, NA, NA, 0, 0, 0, 0, 0, 0, NA, NA))

#### Option B: add MA(8)
model_4b <- Arima(data_train, order = c(0,1,10), xreg = covid_train,
                  fixed = c(NA, NA, 0, 0, 0, 0, 0, NA, 0, NA, NA))
#which one performs better?
AIC(model_4a, model_4b)
BIC(model_4a, model_4b)
#with lower AIC and BIC, model_4b performs better
#The evidence suggests that lag 8 plays a more important role in the residual autocorrelation

#Diagnostic on the residuals from model_4b
residuals_4b <- residuals(model_4b)
Box.test(residuals_4b, lag = 24, type = "Ljung-Box", fitdf = 4) #fail to reject the null of no residual correlation through lag 24
#note fitdf = 4 because we are requesting 4 MA(.)
acf(residuals_4b, lag.max = 24, plot = FALSE)$acf[2:11] #lag 8 is now at -0.027, wayyy below where it was before

#model_4b has good results. Now to confirm that the coefficients of ma 1, 2, 8 and 10 and the covid_dummy remain significant
summary(model_4b) #still significant!

#after all this, model_4b passes diagnostics on both the joint and individual-lags. 
#No detectable residual autocorrelation confirmed by tests, not visuals
Box.test(residuals_4b, lag = 36, type = "Ljung-Box", fitdf = 4)
#extra sanity check - large p-value, fail to reject the null of no autocorrelation. Perfect

#FORECASTING[not really...]
#Out-of-sample validation
##Forecasting forward
fc <- forecast(model_4b, h = 24, xreg = covid_test)

## Compare visually
autoplot(fc) + autolayer(data_test, series = "Actual") +
  coord_cartesian(xlim = c(2023,2027)) +
  labs(title = "ARIMA(0,1,10) forecast vs. actual — 24-month holdout",
       y = "log(RRSFS)", x = "Year") 
#the model did not do a good job
#but the actual data is always in the confidence band, so not horrible.
## Accuracy metrics against the true holdout
accuracy(fc, data_test) #see below
#focus on ACF1 of the test residuals -> if high, the model is consistently missing in the same direction for stretches of time, not just making random noise-like errors.
#Theil's U < 1 means that the model beat the naive forecast; U > 1 means naive won.
#with a Theil's U > 1, this model did not beat the naive forecast..

#Will continue working with this model, but now include either a drift or trend term.

##Option A: Including a drift in the ARIMA model
##a drift lets the model project a steady average growth rate forward.
##a drift makes sense here because the original data does not look like a random walk, it follows a general direction (upward trend)
model_drift <- Arima(data_train, order = c(0,1,10), xreg = covid_train,
                     fixed = c(NA, NA, 0,0,0,0,0, NA, 0, NA, NA, NA),  # one more NA for drift
                     include.drift = TRUE)
summary(model_drift)

##Option B: Including a trend term in the regression
##Worth noting that when d = 1, drift and linear trend are very similar. Since we are working with d = 1, probably best to use drift
trend <- 1:length(data_train) #new variable "trend" containing consecutive integers, starts at 1 and ends at the # of observations in data_train
trend
xreg_trend <- cbind(covid_train, trend) #combines the two variables into one matrix with two columns)
model_trend <- Arima(data_train, order = c(0,1,10), xreg = xreg_trend,
                     fixed = c(NA, NA, 0,0,0,0,0, NA, 0, NA, NA, NA))
summary(model_trend)
#mathematically, the drift coefficient and se is the same as those of trend -- as expected, given d = 1

##Compare information criteria
AIC(model_4b, model_drift, model_trend)
BIC(model_4b, model_drift, model_trend)
##Coefficients are significant?
summary(model_drift) 
summary(model_trend)
##Coefficients are significant and AIC smaller. Going to proceed with drift since we are working with d = 1, and that it improved the model

#Out-of-sample validation with the new model (TREND)
fc_drift <- forecast(model_drift, h = 24, xreg = covid_test)
autoplot(fc_drift) + 
  autolayer(data_test, series = "Actual") +
  coord_cartesian(xlim = c(2024.5, 2027)) +
  labs(title = "ARIMA(0,1,10) + drift — 24-month holdout", y = "log(RRSFS)", x = "Year")
accuracy(fc_drift, data_test) #Smaller ACF1 and Theil's closer 1 (but still above), so the enhanced model performed better

###Looking closer now at the monthly errors to check if the residuals behave like they did in model_4b (growing in one direction only)
compare_df_drift <- data.frame(
  date = time(data_test),
  actual = as.numeric(data_test),
  forecast = as.numeric(fc_drift$mean),
  error = as.numeric(data_test) - as.numeric(fc_drift$mean)
)
print(compare_df_drift) 
#I the first months, the forecast was below the actual figure (positive values). Later on, the forecast was higher than the observed,
#but the magnitude of the difference was different (got bigger and smaller)

#auto.arima model
##with auto.arima, d is determined automatically and searches over (p,q) combinations that are "optimal"
##it also decides whether to include drift/mean terms
##Now, auto.arima does not analyze the residuals with the same depth I did before, so it won't know to include a COVID-dummy
##from my analysis. So will include it so that it is not blindisded by the 2020 shock
auto_model <- auto.arima(data_train, 
                         xreg = covid_train,
                         stepwise = FALSE,    # exhaustive search, slower but thorough
                         approximation = FALSE,  # exact likelihood, more accurate for model comparison
                         trace = FALSE)          # prints every model it tries, so you can see its search
summary(auto_model)
#picked ARIMA(2,1,2)
##Model seems to perform well, but my manually built model has a slightly smaller AIC and BIC!
##Worth noting that the auto.arima never found the 8lag / 10lag structure. It only explores consecutive low orders. I manually included it here.
###My dummy improves the AIC and BIC significantly in this model and the coefficient is significant.

#auto.arima model out-of-sample validation
fc_auto <- forecast(auto_model, h = 24, xreg = covid_test)
accuracy(fc_auto, data_test)

autoplot(fc_auto) + 
  autolayer(data_test, series = "Actual") +
  coord_cartesian(xlim = c(2024, 2027)) +
  labs(title = "auto.arima + drift — 24-month holdout", y = "log(RRSFS)", x = "Year")
##the model_drift performed better. Smaller AIC and BIc, and a Theil's U that is closer to 1 (though still > 1)

##Just as an extra, I will now check whether the shorter-window drift estimate (e.g., last 3-5 years of data)
##is more appropriate than the full 32-year average

## Full sample average monthly log-change (what model_drift's drift term approximates)
full_drift <- mean(diff(data_train))
full_drift

## Last 5 years of training data
recent_5yr <- window(data_train, start = c(2019, 11))
drift_5yr <- mean(diff(recent_5yr))
drift_5yr

## Last 3 years of training data
recent_3yr <- window(data_train, start = c(2021, 11))
drift_3yr <- mean(diff(recent_3yr))
drift_3yr

## Last 10 years, as a middle ground
recent_10yr <- window(data_train, start = c(2014, 11))
drift_10yr <- mean(diff(recent_10yr))
drift_10yr

## What was the actual average drift during the holdout period itself?
actual_drift_holdout <- mean(diff(data_test))
actual_drift_holdout

## Compare all
data.frame(
  window = c("Full sample (1992-2024)", "Last 10yr", "Last 5yr", "Last 3yr", "Actual holdout (2024-2026)"),
  avg_monthly_drift = c(full_drift, drift_10yr, drift_5yr, drift_3yr, actual_drift_holdout)
)
## CONCLUSION
#No fixed window reliably approximates the realized holdout growth rate: the full-sample and 10/5-year estimates are all biased high, 
#while the 3-year estimate overcorrects into negative territory.
#The underlying growth rate of real retail sales might require more sophisticated tools to model.
#Will proceed with model_4b for the forecast into the future
# >>> this section already used data_train/data_test correctly in your
# >>> original -- no change in logic, just confirming it still reads right
# >>> now that the split happens earlier in the script

###############################
###Pulling the actual forecasts
compare_df <- data.frame(
  date = time(data_test),
  actual = as.numeric(data_test),
  forecast = as.numeric(fc$mean),
  error = as.numeric(data_test) - as.numeric(fc$mean)
)
print(compare_df)
#Some notes about this output:
#The forecast goes completely flat from month 10 onward, likely because the longest ma in the model is ma(10). Model limitation I guess
#This impacts the errors, they get larger over time
#This echoes the large ACF1 -> errors grow in the same direction over time




#######
#FORECASTING INTO THE FUTURE
# model_drift was the best performer on every out-of-sample metric (RMSE,
# MAE, MAPE, ACF1, Theil's U) and on in-sample AIC/BIC -- auto_model's AIC/BIC
# only looked better at a glance because of the negative-number sign, not
# because it actually won. Refitting model_drift's structure on the full
# sample for the production forecast.
final_model <- Arima(ln_data_ts, order = c(0,1,10), xreg = covid_dummy,
                     fixed = c(NA, NA, 0, 0, 0, 0, 0, NA, 0, NA, NA, NA),
                     include.drift = TRUE)
final_model

h <- 12
future_covid <- rep(0, h)
fc_future <- forecast(final_model, h = h, xreg = future_covid)

autoplot(fc_future) +
  labs(title = "12-month forecast, real retail sales (RRSFS)",
       y = "log(RRSFS)", x = "Year")
fc_future


###TESTING FOR STRUCTURAL BREAKS
library(strucchange)

# Monthly log growth, training window, with the COVID dummy lined up
dat <- ts.intersect(growth = diff(data_train), covid = covid_train)

# Take the COVID effect out first, so 2020 doesn't show up as the "break"
covid_fit  <- lm(growth ~ covid, data = dat)
growth_adj <- dat[, "growth"] - coef(covid_fit)["covid"] * dat[, "covid"]

# 1. Quandt-Andrews (sup-F): is there one break at an unknown date?
qa <- Fstats(growth_adj ~ 1, from = 0.15)
sctest(qa, type = "supF")
breakdates(breakpoints(qa))
plot(qa, main = "F statistics for a break in mean growth")

# 2. Bai-Perron: how many breaks, and where?
bp <- breakpoints(growth_adj ~ 1, h = 0.15)
summary(bp)        # RSS and BIC for 0, 1, 2, ... breaks
plot(bp)           # pick the number of breaks with the lowest BIC
breakdates(bp)
confint(bp)    
####NO EVIDENCE OF STRUCTURAL BREAK

#shorter trem h = 10% as an alternative
dat_full   <- ts.intersect(growth = diff(ln_data_ts), covid = covid_dummy)
covid_fit_full <- lm(growth ~ covid, data = dat_full)
growth_adj_full <- dat_full[, "growth"] - coef(covid_fit_full)["covid"] * dat_full[, "covid"]

bp_full <- breakpoints(growth_adj_full ~ 1, h = 0.10)
summary(bp_full)