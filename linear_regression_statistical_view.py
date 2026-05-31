import numpy as np
import scipy.stats as stats


class LinearRegressionStatisticalView:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.B_0 = None
        self.B_1 = None
        self.n = None
        self.model = None
        self.x_Bar = None
        self.y_Bar = None
        self.Sxx = None
        self.Sxy = None
        self.SSE = None
        self.SST= None
        self.SSR = None
        self.df_model = None
        self.df_error= None
        self.df_total = None
        self.f_stat = None
        self.f_critical_value = None        
    
    def fit(self, X, y):
        x= np.asanyarray(X)
        y= np.asanyarray(y)
        if x.ndim == 1:
            x= x.reshape(-1, 1)
        
        if y.ndim == 1:
            y= y.reshape(-1, 1)
        
        if len(x) != len(y):
            raise ValueError("The number of samples in X and y must be the same.")  
            
        self.n = len(x)
        self.x_Bar = np.mean(x)
        self.y_Bar = np.mean(y)
        self.Sxx = np.sum(x**2) -self.n *self.x_Bar**2
        self.Sxy = np.sum((x - self.x_Bar) * (y - self.y_Bar))
        self.B_1= self.Sxy / self.Sxx
        self.B_0 = self.y_Bar - self.B_1 * self.x_Bar
        y_hat= self.B_0 + self.B_1 * x
        self.SSR= np.sum((y_hat - self.y_Bar)**2)
        self.SSE= np.sum((y - y_hat)**2)
        self.SST=self.SSR + self.SSE
        self.df_model=1
        self.df_error= self.n - 2
        self.df_total = self.n - 1
        
            
    def f_statistic(self)-> float:
        if self.SSR is None or self.SSE is None:
            raise ValueError("Model must be fitted before calculating F-statistic.")
        
        MSR = self.SSR / self.df_model
        MSE = self.SSE / self.df_error
        f_stat_value = MSR / MSE
        return float(f_stat_value)
    
    
    
    def f_critical(self)-> float:
            if self.df_model is None or self.df_error is None:
                raise ValueError("Model must be fitted before calculating F-critical value.")
            self.f_critical_value  = stats.f.ppf(1 - self.alpha, self.df_model, self.df_error)
            return self.f_critical_value   
        
         
    
    def beta_confidence_intervals(self)-> dict:
        if self.B_0 is None or self.SSE is None:
            raise ValueError("Model must be fitted before calculating confidence interval for Beta_0.")
        
        se_B_0 = np.sqrt(self.SSE / self.df_error * (1 / self.n + self.x_Bar**2 / self.Sxx))
        se_B_1 = np.sqrt(self.SSE / self.df_error / self.Sxx)
        t_critical = stats.t.ppf(1 - self.alpha / 2, self.df_error)
        lower_bound = self.B_0 - t_critical * se_B_0
        upper_bound = self.B_0 + t_critical * se_B_0
        return {
            "beta_0": (self.B_0-t_critical * se_B_0, self.B_0+t_critical * se_B_0),
            "beta_1": (self.B_1-t_critical * se_B_1, self.B_1+t_critical * se_B_1)
        }
        
        
        
    def degrees_of_freedom(self)-> dict:
        if self.df_model is None or self.df_error is None or self.df_total is None:
            raise ValueError("Model must be fitted before calculating degrees of freedom.")
        return {
            "df_model": self.df_model,
            "df_resid": self.df_error,
            "df_total": self.df_total
        } 
    
    def r_squared(self)-> float:
        if self.SSR is None or self.SST is None:
            raise ValueError("Model must be fitted before calculating R-squared.")
        
        r_squared = self.SSR / self.SST
        return r_squared
    
    def r(self)-> float:
        r_squared = self.r_squared()
        return float(np.sign(self.B_1) * np.sqrt(r_squared))
    
           
    def summary(self)-> dict:
        if self.B_0 is None or self.B_1 is None:
            raise ValueError("Model must be fitted before generating summary.")
        
        return{
        "f_critical": self.f_critical(),
          "f_stat": self.f_statistic(),
          "beta_confidence_intervals": {
              "beta_0": self.beta_confidence_intervals()["beta_0"],
              "beta_1": self.beta_confidence_intervals()["beta_1"]
          },
          "degrees_of_freedom": {
              'df_model': self.df_model,
              'df_resid': self.df_error,
              'df_total': self.df_total
              },
          "r_squared": self.r_squared(),
          "r": self.r() 
        }
        
    
    
    
def compare(df,x_col_1:str , x_col_2:str, y_col:str, alpha:float=0.05):
    x1 = df[x_col_1]
    x2 = df[x_col_2]
    y = df[y_col]
    
    model1 = LinearRegressionStatisticalView(alpha)
    model1.fit(df[x_col_1],df[y_col])
    
    model2 = LinearRegressionStatisticalView(alpha)
    model2.fit(df[x_col_2], df[y_col])
    
    summary1 = model1.summary()
    summary2 = model2.summary()
    
    return {
        "predictor_1": x_col_1,
        "predictor_2": x_col_2,
        "f_stat_1": summary1["f_stat"],
        "f_stat_2": summary2["f_stat"],
        "best_predictor": x_col_1 if summary1["f_stat"] > summary2["f_stat"] else x_col_2 
    }
        