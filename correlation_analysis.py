#!/user/bin/env python3
# -*- coding: utf-8 -*-
'''
污染物相关性分析模块
计算不同污染物之间、污染物和气象因素之间的相关系数矩阵
生成相关性热力图，并输出分析结论
'''

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
from datetime import datetime

dic = {"Aotizhongxin": "奥体中心", "Changping": "昌平", "Dingling": "定陵", "Dongsi": "东四", "Guanyuan": "官园",
       "Gucheng": "古城", "Huairou": "怀柔", "Nongzhanguan": "农展馆", "Shunyi": "顺义", "Tiantan": "天坛", "Wanliu": "万柳",
       "Wanshouxigong": "万寿西宫"}

Cities = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
          "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]

pollutant_cols = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
meteorological_cols = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']

pollutant_names = {
    'PM2.5': 'PM2.5',
    'PM10': 'PM10',
    'SO2': '二氧化硫',
    'NO2': '二氧化氮',
    'CO': '一氧化碳',
    'O3': '臭氧',
    'TEMP': '温度',
    'PRES': '气压',
    'DEWP': '露点',
    'RAIN': '降雨',
    'WSPM': '风速'
}


def load_raw_data(station):
    file_path = f'./data/PRSA_Data_{station}.csv'
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
        return df
    return None


def convert_to_daily(df):
    df['date'] = df['datetime'].dt.date
    
    daily_agg = df.groupby('date').agg({
        'PM2.5': 'mean',
        'PM10': 'mean',
        'SO2': 'mean',
        'NO2': 'mean',
        'CO': 'mean',
        'O3': 'mean',
        'TEMP': 'mean',
        'PRES': 'mean',
        'DEWP': 'mean',
        'RAIN': 'sum',
        'WSPM': 'mean'
    }).reset_index()
    
    daily_agg = daily_agg.dropna()
    
    return daily_agg


def calculate_correlation_matrix(df, cols):
    corr_matrix = df[cols].corr(method='pearson')
    return corr_matrix


def plot_correlation_heatmap(corr_matrix, title, output_path, figsize=(12, 10)):
    fig, ax = plt.subplots(figsize=figsize)
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5, "label": "相关系数"},
                annot=True, fmt='.2f', annot_kws={"size": 10}, ax=ax)
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def analyze_correlation_results(corr_matrix, threshold_high=0.7, threshold_medium=0.5):
    conclusions = []
    
    correlations = []
    cols = corr_matrix.columns.tolist()
    
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = corr_matrix.iloc[i, j]
            if not pd.isna(corr_val):
                correlations.append({
                    'var1': cols[i],
                    'var2': cols[j],
                    'correlation': corr_val,
                    'abs_correlation': abs(corr_val)
                })
    
    correlations.sort(key=lambda x: x['abs_correlation'], reverse=True)
    
    high_positive = [c for c in correlations if c['correlation'] >= threshold_high]
    high_negative = [c for c in correlations if c['correlation'] <= -threshold_high]
    medium_positive = [c for c in correlations if threshold_medium <= c['correlation'] < threshold_high]
    medium_negative = [c for c in correlations if -threshold_high < c['correlation'] <= -threshold_medium]
    
    return {
        'all_correlations': correlations,
        'high_positive': high_positive,
        'high_negative': high_negative,
        'medium_positive': medium_positive,
        'medium_negative': medium_negative
    }


def generate_correlation_report(analysis_results, station, output_dir):
    station_name = dic.get(station, station)
    
    report_lines = [
        "=" * 70,
        f"污染物与气象因素相关性分析报告 - {station_name}站点",
        "=" * 70,
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "分析说明:",
        "- 本报告基于 Pearson 相关系数分析各变量之间的线性关系",
        "- 相关系数范围: [-1, 1]",
        "- |r| >= 0.7: 强相关",
        "- 0.5 <= |r| < 0.7: 中等相关",
        "- |r| < 0.5: 弱相关或无相关",
        "",
        "=" * 70,
        "一、污染物之间的强相关性分析",
        "=" * 70,
        ""
    ]
    
    pollutant_high_pos = [c for c in analysis_results['high_positive'] 
                          if c['var1'] in pollutant_cols and c['var2'] in pollutant_cols]
    pollutant_high_neg = [c for c in analysis_results['high_negative']
                          if c['var1'] in pollutant_cols and c['var2'] in pollutant_cols]
    
    if pollutant_high_pos:
        report_lines.append("【强正相关的污染物对】:")
        for c in pollutant_high_pos:
            name1 = pollutant_names.get(c['var1'], c['var1'])
            name2 = pollutant_names.get(c['var2'], c['var2'])
            report_lines.append(f"  - {name1} 与 {name2}: r = {c['correlation']:.3f}")
        report_lines.append("")
    
    if pollutant_high_neg:
        report_lines.append("【强负相关的污染物对】:")
        for c in pollutant_high_neg:
            name1 = pollutant_names.get(c['var1'], c['var1'])
            name2 = pollutant_names.get(c['var2'], c['var2'])
            report_lines.append(f"  - {name1} 与 {name2}: r = {c['correlation']:.3f}")
        report_lines.append("")
    
    if not pollutant_high_pos and not pollutant_high_neg:
        report_lines.append("  本站点污染物之间未发现强相关性 (|r| >= 0.7)")
        report_lines.append("")
    
    report_lines.extend([
        "=" * 70,
        "二、PM2.5 与其他因素的相关性分析",
        "=" * 70,
        ""
    ])
    
    pm25_corrs = [c for c in analysis_results['all_correlations'] 
                  if c['var1'] == 'PM2.5' or c['var2'] == 'PM2.5']
    
    for c in pm25_corrs:
        other_var = c['var2'] if c['var1'] == 'PM2.5' else c['var1']
        name = pollutant_names.get(other_var, other_var)
        corr_type = "强正相关" if c['correlation'] >= 0.7 else \
                   ("中等正相关" if c['correlation'] >= 0.5 else \
                   ("强负相关" if c['correlation'] <= -0.7 else \
                   ("中等负相关" if c['correlation'] <= -0.5 else "弱相关")))
        report_lines.append(f"  PM2.5 与 {name}: r = {c['correlation']:.3f} ({corr_type})")
    
    report_lines.extend([
        "",
        "=" * 70,
        "三、臭氧(O3)与气象因素的相关性分析",
        "=" * 70,
        ""
    ])
    
    o3_meteo_corrs = [c for c in analysis_results['all_correlations']
                      if (c['var1'] == 'O3' and c['var2'] in meteorological_cols) or
                         (c['var2'] == 'O3' and c['var1'] in meteorological_cols)]
    
    for c in o3_meteo_corrs:
        meteo_var = c['var2'] if c['var1'] == 'O3' else c['var1']
        name = pollutant_names.get(meteo_var, meteo_var)
        corr_type = "强正相关" if c['correlation'] >= 0.7 else \
                   ("中等正相关" if c['correlation'] >= 0.5 else \
                   ("强负相关" if c['correlation'] <= -0.7 else \
                   ("中等负相关" if c['correlation'] <= -0.5 else "弱相关")))
        report_lines.append(f"  O3 与 {name}: r = {c['correlation']:.3f} ({corr_type})")
    
    report_lines.extend([
        "",
        "=" * 70,
        "四、主要结论",
        "=" * 70,
        ""
    ])
    
    if pollutant_high_pos:
        top_pollutant = pollutant_high_pos[0]
        name1 = pollutant_names.get(top_pollutant['var1'], top_pollutant['var1'])
        name2 = pollutant_names.get(top_pollutant['var2'], top_pollutant['var2'])
        report_lines.append(f"1. {name1}与{name2}呈强正相关 (r = {top_pollutant['correlation']:.3f})，")
        report_lines.append(f"   表明这两种污染物可能来自相似的污染源或具有相似的扩散特性。")
        report_lines.append("")
    
    pm25_temp_corr = [c for c in pm25_corrs 
                       if (c['var1'] == 'TEMP' or c['var2'] == 'TEMP')]
    if pm25_temp_corr:
        corr_val = pm25_temp_corr[0]['correlation']
        if corr_val < 0:
            report_lines.append(f"2. PM2.5与温度呈负相关 (r = {corr_val:.3f})，")
            report_lines.append("   表明温度较高时，大气对流增强，有利于污染物扩散。")
        else:
            report_lines.append(f"2. PM2.5与温度呈正相关 (r = {corr_val:.3f})")
        report_lines.append("")
    
    pm25_wind_corr = [c for c in pm25_corrs
                       if (c['var1'] == 'WSPM' or c['var2'] == 'WSPM')]
    if pm25_wind_corr:
        corr_val = pm25_wind_corr[0]['correlation']
        if corr_val < -0.3:
            report_lines.append(f"3. PM2.5与风速呈明显负相关 (r = {corr_val:.3f})，")
            report_lines.append("   说明风速越大，越有利于污染物的扩散和稀释。")
        elif corr_val > 0.3:
            report_lines.append(f"3. PM2.5与风速呈正相关 (r = {corr_val:.3f})，")
            report_lines.append("   可能与大风带来的二次扬尘有关。")
        else:
            report_lines.append(f"3. PM2.5与风速相关性较弱 (r = {corr_val:.3f})")
        report_lines.append("")
    
    o3_temp_corr = [c for c in o3_meteo_corrs
                     if (c['var1'] == 'TEMP' or c['var2'] == 'TEMP')]
    if o3_temp_corr:
        corr_val = o3_temp_corr[0]['correlation']
        if corr_val > 0.5:
            report_lines.append(f"4. 臭氧(O3)与温度呈强正相关 (r = {corr_val:.3f})，")
            report_lines.append("   这符合臭氧生成规律：高温强光照条件下，光化学反应加剧，臭氧浓度升高。")
        report_lines.append("")
    
    report_lines.extend([
        "=" * 70,
        "报告结束",
        "=" * 70
    ])
    
    report_content = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, f'{station_name}_相关性分析报告.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return report_path


def run_correlation_analysis(station='Aotizhongxin', output_dir='./output/correlation'):
    os.makedirs(output_dir, exist_ok=True)
    
    station_name = dic.get(station, station)
    print(f"\n正在处理 {station_name} 站点的相关性分析...")
    
    df_raw = load_raw_data(station)
    if df_raw is None:
        print(f"错误: 无法加载 {station} 站点的原始数据")
        return None
    
    df_daily = convert_to_daily(df_raw)
    
    all_cols = pollutant_cols + meteorological_cols
    
    pollutant_corr = calculate_correlation_matrix(df_daily, pollutant_cols)
    all_corr = calculate_correlation_matrix(df_daily, all_cols)
    
    pollutant_heatmap_path = os.path.join(output_dir, f'{station_name}_污染物相关性热力图.png')
    plot_correlation_heatmap(
        pollutant_corr,
        f'{station_name}站点 - 污染物相关性热力图',
        pollutant_heatmap_path,
        figsize=(10, 8)
    )
    print(f"  污染物相关性热力图已保存: {pollutant_heatmap_path}")
    
    all_heatmap_path = os.path.join(output_dir, f'{station_name}_综合相关性热力图.png')
    all_corr_renamed = all_corr.rename(columns=pollutant_names, index=pollutant_names)
    plot_correlation_heatmap(
        all_corr_renamed,
        f'{station_name}站点 - 污染物与气象因素综合相关性热力图',
        all_heatmap_path,
        figsize=(12, 10)
    )
    print(f"  综合相关性热力图已保存: {all_heatmap_path}")
    
    analysis_results = analyze_correlation_results(all_corr)
    
    report_path = generate_correlation_report(analysis_results, station, output_dir)
    print(f"  分析报告已保存: {report_path}")
    
    return {
        'pollutant_corr_matrix': pollutant_corr,
        'all_corr_matrix': all_corr,
        'pollutant_heatmap': pollutant_heatmap_path,
        'all_heatmap': all_heatmap_path,
        'report': report_path,
        'analysis': analysis_results
    }


if __name__ == '__main__':
    print("=" * 60)
    print("污染物相关性分析模块")
    print("=" * 60)
    
    target_station = 'Aotizhongxin'
    print(f"\n目标站点: {dic.get(target_station, target_station)}")
    
    results = run_correlation_analysis(station=target_station)
    
    if results:
        print("\n" + "=" * 60)
        print("相关性分析完成!")
        print("=" * 60)
