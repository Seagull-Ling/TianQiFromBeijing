#!/user/bin/env python3
# -*- coding: utf-8 -*-
'''
空气质量趋势预测模块
实现移动平均、指数平滑、线性回归、多项式拟合等预测模型
预测 PM2.5、PM10 或 AQI 的变化趋势
'''

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error

dic = {"Aotizhongxin": "奥体中心", "Changping": "昌平", "Dingling": "定陵", "Dongsi": "东四", "Guanyuan": "官园",
       "Gucheng": "古城", "Huairou": "怀柔", "Nongzhanguan": "农展馆", "Shunyi": "顺义", "Tiantan": "天坛", "Wanliu": "万柳",
       "Wanshouxigong": "万寿西宫"}

Cities = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
          "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
years = ['2013', '2014', '2015', '2016', '2017']
keys = ["PM25", "PM10", "SO2", "NO2", "CO", "O3"]


def load_station_data(station):
    all_data = []
    for year in years:
        file_path = f'./data/{station}/{station}_{year}.csv'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, header=None,
                             names=["Date", "PM25", "PM10", "SO2", "NO2", "CO", "O3"])
            df['Date'] = pd.to_datetime(df['Date'])
            all_data.append(df)
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values('Date').reset_index(drop=True)
        return combined
    return None


def moving_average_prediction(data, column, window=7, forecast_days=30):
    series = data[column].values
    dates = data['Date'].values
    
    ma = []
    for i in range(len(series)):
        if i < window:
            ma.append(np.mean(series[:i+1]))
        else:
            ma.append(np.mean(series[i-window:i]))
    ma = np.array(ma)
    
    last_ma = np.mean(series[-window:])
    forecast = np.full(forecast_days, last_ma)
    
    last_date = dates[-1]
    forecast_dates = [last_date + np.timedelta64(i+1, 'D') for i in range(forecast_days)]
    
    train_size = int(len(series) * 0.8)
    train, test = series[:train_size], series[train_size:]
    
    test_ma = []
    for i in range(len(test)):
        if train_size + i < window:
            val = np.mean(series[:train_size + i + 1])
        else:
            val = np.mean(series[train_size + i - window:train_size + i])
        test_ma.append(val)
    
    mse = mean_squared_error(test, test_ma)
    mae = mean_absolute_error(test, test_ma)
    rmse = np.sqrt(mse)
    
    return {
        'historical': series,
        'historical_dates': dates,
        'fitted': ma,
        'forecast': forecast,
        'forecast_dates': np.array(forecast_dates),
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'method': '移动平均'
    }


def exponential_smoothing_prediction(data, column, forecast_days=30):
    series = data[column].values
    dates = data['Date'].values
    
    use_statsmodels = False
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        use_statsmodels = True
    except ImportError:
        use_statsmodels = False
    
    if use_statsmodels:
        try:
            model = ExponentialSmoothing(series, trend='add', seasonal=None, initialization_method="estimated")
            fit = model.fit()
            fitted = fit.fittedvalues
            forecast = fit.forecast(forecast_days)
        except:
            use_statsmodels = False
    
    if not use_statsmodels:
        alpha = 0.3
        fitted = np.zeros(len(series))
        fitted[0] = series[0]
        for i in range(1, len(series)):
            fitted[i] = alpha * series[i] + (1 - alpha) * fitted[i-1]
        last_level = alpha * series[-1] + (1 - alpha) * fitted[-1]
        forecast = np.full(forecast_days, last_level)
    
    train_size = int(len(series) * 0.8)
    train, test = series[:train_size], series[train_size:]
    
    if use_statsmodels:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            model_test = ExponentialSmoothing(train, trend='add', seasonal=None, initialization_method="estimated")
            fit_test = model_test.fit()
            test_forecast = fit_test.forecast(len(test))
            mse = mean_squared_error(test, test_forecast)
            mae = mean_absolute_error(test, test_forecast)
            rmse = np.sqrt(mse)
        except:
            use_statsmodels = False
    
    if not use_statsmodels:
        alpha = 0.3
        test_fitted = np.zeros(len(train))
        test_fitted[0] = train[0]
        for i in range(1, len(train)):
            test_fitted[i] = alpha * train[i] + (1 - alpha) * test_fitted[i-1]
        last_level_test = alpha * train[-1] + (1 - alpha) * test_fitted[-1]
        test_forecast = np.full(len(test), last_level_test)
        mse = mean_squared_error(test, test_forecast)
        mae = mean_absolute_error(test, test_forecast)
        rmse = np.sqrt(mse)
    
    last_date = dates[-1]
    forecast_dates = [last_date + np.timedelta64(i+1, 'D') for i in range(forecast_days)]
    
    return {
        'historical': series,
        'historical_dates': dates,
        'fitted': fitted,
        'forecast': forecast,
        'forecast_dates': np.array(forecast_dates),
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'method': '指数平滑'
    }


def linear_regression_prediction(data, column, forecast_days=30):
    series = data[column].values
    dates = data['Date'].values
    
    X = np.arange(len(series)).reshape(-1, 1)
    y = series
    
    model = LinearRegression()
    model.fit(X, y)
    fitted = model.predict(X)
    
    X_forecast = np.arange(len(series), len(series) + forecast_days).reshape(-1, 1)
    forecast = model.predict(X_forecast)
    
    train_size = int(len(series) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    model_test = LinearRegression()
    model_test.fit(X_train, y_train)
    y_pred = model_test.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    last_date = dates[-1]
    forecast_dates = [last_date + np.timedelta64(i+1, 'D') for i in range(forecast_days)]
    
    return {
        'historical': series,
        'historical_dates': dates,
        'fitted': fitted,
        'forecast': forecast,
        'forecast_dates': np.array(forecast_dates),
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'method': '线性回归',
        'coef': model.coef_[0],
        'intercept': model.intercept_
    }


def polynomial_regression_prediction(data, column, degree=3, forecast_days=30):
    series = data[column].values
    dates = data['Date'].values
    
    X = np.arange(len(series)).reshape(-1, 1)
    y = series
    
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    
    model = LinearRegression()
    model.fit(X_poly, y)
    fitted = model.predict(X_poly)
    
    X_forecast = np.arange(len(series), len(series) + forecast_days).reshape(-1, 1)
    X_forecast_poly = poly.transform(X_forecast)
    forecast = model.predict(X_forecast_poly)
    
    train_size = int(len(series) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    X_train_poly = poly.transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    model_test = LinearRegression()
    model_test.fit(X_train_poly, y_train)
    y_pred = model_test.predict(X_test_poly)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    last_date = dates[-1]
    forecast_dates = [last_date + np.timedelta64(i+1, 'D') for i in range(forecast_days)]
    
    return {
        'historical': series,
        'historical_dates': dates,
        'fitted': fitted,
        'forecast': forecast,
        'forecast_dates': np.array(forecast_dates),
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'method': f'{degree}次多项式拟合',
        'degree': degree
    }


def plot_prediction_results(result, station, column, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{dic.get(station, station)}站点 {column} 空气质量趋势预测', fontsize=16, fontweight='bold')
    
    plot_idx = 0
    
    for method_name, res in result.items():
        if isinstance(res, dict):
            row = plot_idx // 2
            col = plot_idx % 2
            ax = axes[row, col]
            
            ax.plot(res['historical_dates'], res['historical'], 'b-', label='历史真实值', alpha=0.6)
            ax.plot(res['historical_dates'], res['fitted'], 'g--', label='拟合值', alpha=0.8)
            ax.plot(res['forecast_dates'], res['forecast'], 'r-', linewidth=2, label='预测值')
            
            error_text = f"MSE: {res['mse']:.2f}\nMAE: {res['mae']:.2f}\nRMSE: {res['rmse']:.2f}"
            ax.text(0.02, 0.98, error_text, transform=ax.transAxes,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_title(f"{res['method']}模型", fontsize=12)
            ax.set_xlabel('日期')
            ax.set_ylabel(column + ' 浓度')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            plot_idx += 1
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    station_name = dic.get(station, station)
    output_path = os.path.join(output_dir, f'{station_name}_{column}_趋势预测.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def generate_prediction_report(results, station, column, output_dir):
    station_name = dic.get(station, station)
    report_lines = [
        "=" * 60,
        f"空气质量趋势预测报告 - {station_name}站点 {column}",
        "=" * 60,
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "预测模型说明:",
        "- 移动平均: 使用最近7天的平均值进行预测",
        "- 指数平滑: 对历史数据赋予不同权重进行平滑预测",
        "- 线性回归: 假设趋势呈线性变化",
        "- 多项式拟合: 使用3次多项式捕捉非线性趋势",
        "",
        "误差指标说明:",
        "- MSE (均方误差): 预测值与真实值差的平方的平均值",
        "- MAE (平均绝对误差): 预测值与真实值绝对差的平均值",
        "- RMSE (均方根误差): MSE的平方根，与原始数据单位一致",
        "",
        "-" * 60,
        "各模型预测误差对比:",
        "-" * 60,
        ""
    ]
    
    error_comparison = []
    for method_name, res in results.items():
        if isinstance(res, dict):
            error_comparison.append({
                'method': res['method'],
                'mse': res['mse'],
                'mae': res['mae'],
                'rmse': res['rmse']
            })
    
    error_comparison.sort(key=lambda x: x['rmse'])
    
    for ec in error_comparison:
        report_lines.append(f"\n【{ec['method']}】")
        report_lines.append(f"  MSE:  {ec['mse']:.4f}")
        report_lines.append(f"  MAE:  {ec['mae']:.4f}")
        report_lines.append(f"  RMSE: {ec['rmse']:.4f}")
    
    report_lines.extend([
        "",
        "-" * 60,
        "结论与建议:",
        "-" * 60,
        "",
        f"1. 根据 RMSE 指标，{error_comparison[0]['method']}模型在本数据集上表现最佳",
        f"2. 建议优先使用 {error_comparison[0]['method']} 进行后续预测分析",
        "3. 预测结果仅供参考，实际空气质量受多种因素影响",
        "",
        "=" * 60
    ])
    
    report_content = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, f'{station_name}_{column}_预测报告.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return report_path


def run_trend_prediction(station='Aotizhongxin', columns=None, forecast_days=30, output_dir='./output/prediction'):
    if columns is None:
        columns = ['PM25', 'PM10']
    
    os.makedirs(output_dir, exist_ok=True)
    
    data = load_station_data(station)
    if data is None:
        print(f"错误: 无法加载 {station} 站点的数据")
        return None
    
    results_summary = {}
    
    for col in columns:
        print(f"\n正在处理 {dic.get(station, station)} 站点的 {col} 预测...")
        
        results = {}
        results['moving_average'] = moving_average_prediction(data, col, window=7, forecast_days=forecast_days)
        results['exponential_smoothing'] = exponential_smoothing_prediction(data, col, forecast_days=forecast_days)
        results['linear_regression'] = linear_regression_prediction(data, col, forecast_days=forecast_days)
        results['polynomial'] = polynomial_regression_prediction(data, col, degree=3, forecast_days=forecast_days)
        
        plot_path = plot_prediction_results(results, station, col, output_dir)
        report_path = generate_prediction_report(results, station, col, output_dir)
        
        results_summary[col] = {
            'plot': plot_path,
            'report': report_path,
            'results': results
        }
        
        print(f"  图表已保存: {plot_path}")
        print(f"  报告已保存: {report_path}")
    
    return results_summary


if __name__ == '__main__':
    print("=" * 60)
    print("空气质量趋势预测模块")
    print("=" * 60)
    
    target_station = 'Aotizhongxin'
    target_columns = ['PM25', 'PM10']
    
    print(f"\n目标站点: {dic.get(target_station, target_station)}")
    print(f"预测指标: {', '.join(target_columns)}")
    print(f"预测天数: 30天")
    
    results = run_trend_prediction(
        station=target_station,
        columns=target_columns,
        forecast_days=30
    )
    
    if results:
        print("\n" + "=" * 60)
        print("预测完成!")
        print("=" * 60)
