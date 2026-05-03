#!/user/bin/env python3
# -*- coding: utf-8 -*-
'''
AQI 计算和等级分析模块
根据国家空气质量指数计算方法计算每日 AQI
判断空气质量等级，生成相关图表
'''

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
from datetime import datetime
from collections import Counter

dic = {"Aotizhongxin": "奥体中心", "Changping": "昌平", "Dingling": "定陵", "Dongsi": "东四", "Guanyuan": "官园",
       "Gucheng": "古城", "Huairou": "怀柔", "Nongzhanguan": "农展馆", "Shunyi": "顺义", "Tiantan": "天坛", "Wanliu": "万柳",
       "Wanshouxigong": "万寿西宫"}

Cities = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
          "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
years = ['2013', '2014', '2015', '2016', '2017']

AQI_BREAKPOINTS = {
    'PM2.5': [0, 35, 75, 115, 150, 250, 350, 500],
    'PM10': [0, 50, 150, 250, 350, 420, 500, 600],
    'SO2': [0, 50, 150, 475, 800, 1600, 2100, 2620],
    'NO2': [0, 40, 80, 180, 280, 565, 750, 940],
    'CO': [0, 2, 4, 14, 24, 36, 48, 60],
    'O3': [0, 100, 160, 215, 265, 800, 1000, 1200]
}

AQI_LEVELS = [0, 50, 100, 150, 200, 300, 400, 500]

AQI_GRADES = {
    (0, 50): {'grade': '一级', 'category': '优', 'color': '#00e400'},
    (51, 100): {'grade': '二级', 'category': '良', 'color': '#ffff00'},
    (101, 150): {'grade': '三级', 'category': '轻度污染', 'color': '#ff7e00'},
    (151, 200): {'grade': '四级', 'category': '中度污染', 'color': '#ff0000'},
    (201, 300): {'grade': '五级', 'category': '重度污染', 'color': '#99004c'},
    (301, 500): {'grade': '六级', 'category': '严重污染', 'color': '#7e0023'}
}

AQI_COLORS = ['#00e400', '#ffff00', '#ff7e00', '#ff0000', '#99004c', '#7e0023']
AQI_LABELS = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']


def calculate_iaqi(concentration, pollutant):
    if pd.isna(concentration) or concentration < 0:
        return np.nan
    
    breakpoints = AQI_BREAKPOINTS[pollutant]
    
    if concentration <= breakpoints[0]:
        return 0
    if concentration >= breakpoints[-1]:
        return 500
    
    for i in range(len(breakpoints) - 1):
        if breakpoints[i] < concentration <= breakpoints[i + 1]:
            iaqi_low = AQI_LEVELS[i]
            iaqi_high = AQI_LEVELS[i + 1]
            conc_low = breakpoints[i]
            conc_high = breakpoints[i + 1]
            
            iaqi = (iaqi_high - iaqi_low) / (conc_high - conc_low) * (concentration - conc_low) + iaqi_low
            return round(iaqi)
    
    return np.nan


def get_aqi_grade(aqi):
    if pd.isna(aqi):
        return {'grade': '未知', 'category': '未知', 'color': '#888888', 'level': -1}
    
    aqi = int(aqi)
    level = 0
    if aqi <= 50:
        level = 0
    elif aqi <= 100:
        level = 1
    elif aqi <= 150:
        level = 2
    elif aqi <= 200:
        level = 3
    elif aqi <= 300:
        level = 4
    else:
        level = 5
    
    grades = [
        {'grade': '一级', 'category': '优', 'color': '#00e400', 'level': 0},
        {'grade': '二级', 'category': '良', 'color': '#ffff00', 'level': 1},
        {'grade': '三级', 'category': '轻度污染', 'color': '#ff7e00', 'level': 2},
        {'grade': '四级', 'category': '中度污染', 'color': '#ff0000', 'level': 3},
        {'grade': '五级', 'category': '重度污染', 'color': '#99004c', 'level': 4},
        {'grade': '六级', 'category': '严重污染', 'color': '#7e0023', 'level': 5}
    ]
    return grades[level]


def load_station_data_with_meteo(station):
    raw_file = f'./data/PRSA_Data_{station}.csv'
    if os.path.exists(raw_file):
        df = pd.read_csv(raw_file)
        df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
        df['date'] = df['datetime'].dt.date
        
        daily_agg = df.groupby('date').agg({
            'PM2.5': 'mean',
            'PM10': 'mean',
            'SO2': 'mean',
            'NO2': 'mean',
            'CO': 'mean',
            'O3': 'mean'
        }).reset_index()
        
        return daily_agg
    return None


def load_processed_station_data(station):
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


def calculate_daily_aqi(df, use_processed=True):
    result_df = df.copy()
    
    if use_processed:
        pollutant_map = {
            'PM25': 'PM2.5',
            'PM10': 'PM10',
            'SO2': 'SO2',
            'NO2': 'NO2',
            'CO': 'CO',
            'O3': 'O3'
        }
        
        for col, pollutant in pollutant_map.items():
            if col in df.columns:
                if pollutant == 'CO':
                    co_converted = df[col] / 1000 * 1.16
                    result_df[f'IAQI_{col}'] = co_converted.apply(lambda x: calculate_iaqi(x, pollutant))
                else:
                    result_df[f'IAQI_{col}'] = df[col].apply(lambda x: calculate_iaqi(x, pollutant))
        
        iaqi_cols = [c for c in result_df.columns if c.startswith('IAQI_')]
        result_df['AQI'] = result_df[iaqi_cols].max(axis=1, skipna=True)
        result_df['PrimaryPollutant'] = result_df.apply(
            lambda row: _get_primary_pollutant(row, iaqi_cols, pollutant_map), axis=1
        )
    else:
        pollutants = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
        for pollutant in pollutants:
            if pollutant in df.columns:
                if pollutant == 'CO':
                    co_converted = df[pollutant] / 1000 * 1.16
                    result_df[f'IAQI_{pollutant}'] = co_converted.apply(lambda x: calculate_iaqi(x, pollutant))
                else:
                    result_df[f'IAQI_{pollutant}'] = df[pollutant].apply(lambda x: calculate_iaqi(x, pollutant))
        
        iaqi_cols = [c for c in result_df.columns if c.startswith('IAQI_')]
        result_df['AQI'] = result_df[iaqi_cols].max(axis=1, skipna=True)
    
    result_df['AQI'] = result_df['AQI'].round().astype('Int64')
    
    grade_info = result_df['AQI'].apply(get_aqi_grade)
    result_df['Grade'] = grade_info.apply(lambda x: x['grade'])
    result_df['Category'] = grade_info.apply(lambda x: x['category'])
    result_df['Level'] = grade_info.apply(lambda x: x['level'])
    result_df['Color'] = grade_info.apply(lambda x: x['color'])
    
    return result_df


def _get_primary_pollutant(row, iaqi_cols, pollutant_map):
    max_iaqi = row['AQI']
    if pd.isna(max_iaqi) or max_iaqi < 50:
        return '无'
    
    reverse_map = {v: k for k, v in pollutant_map.items()}
    
    primaries = []
    for col in iaqi_cols:
        pollutant = col.replace('IAQI_', '')
        if row[col] == max_iaqi:
            if pollutant in reverse_map:
                primaries.append(reverse_map[pollutant])
            else:
                primaries.append(pollutant)
    
    return ','.join(primaries) if primaries else '无'


def plot_aqi_distribution(aqi_df, station, output_dir):
    station_name = dic.get(station, station)
    
    category_counts = aqi_df['Category'].value_counts().reindex(AQI_LABELS, fill_value=0)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1 = axes[0]
    bars = ax1.bar(category_counts.index, category_counts.values, color=AQI_COLORS, edgecolor='black')
    
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}\n({height/len(aqi_df)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)
    
    ax1.set_xlabel('空气质量等级')
    ax1.set_ylabel('天数')
    ax1.set_title(f'{station_name}站点 - 空气质量等级分布', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        category_counts.values,
        labels=category_counts.index,
        colors=AQI_COLORS,
        autopct='%1.1f%%',
        startangle=90,
        explode=[0.05 if i == category_counts.values.argmax() else 0 for i in range(len(category_counts))]
    )
    ax2.set_title(f'{station_name}站点 - 空气质量等级占比', fontsize=14, fontweight='bold')
    ax2.axis('equal')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{station_name}_AQI等级分布图.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def plot_aqi_time_series(aqi_df, station, output_dir):
    station_name = dic.get(station, station)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    
    ax1 = axes[0]
    date_col = 'Date' if 'Date' in aqi_df.columns else 'date'
    dates = pd.to_datetime(aqi_df[date_col])
    
    categories = aqi_df['Category'].values
    colors = [get_aqi_grade(aqi)['color'] for aqi in aqi_df['AQI']]
    
    scatter = ax1.scatter(dates, aqi_df['AQI'], c=colors, s=20, alpha=0.7)
    
    ax1.axhline(y=50, color='#00e400', linestyle='--', alpha=0.5, label='优')
    ax1.axhline(y=100, color='#ffff00', linestyle='--', alpha=0.5, label='良')
    ax1.axhline(y=150, color='#ff7e00', linestyle='--', alpha=0.5, label='轻度污染')
    ax1.axhline(y=200, color='#ff0000', linestyle='--', alpha=0.5, label='中度污染')
    ax1.axhline(y=300, color='#99004c', linestyle='--', alpha=0.5, label='重度污染')
    
    ma7 = aqi_df['AQI'].rolling(7, center=True).mean()
    ax1.plot(dates, ma7, 'b-', linewidth=2, label='7日移动平均')
    
    ax1.set_xlabel('日期')
    ax1.set_ylabel('AQI')
    ax1.set_title(f'{station_name}站点 - AQI 时间序列图', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', ncol=3)
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    ax2 = axes[1]
    aqi_df_copy = aqi_df.copy()
    aqi_df_copy['month'] = pd.to_datetime(aqi_df_copy[date_col]).dt.to_period('M')
    monthly_avg = aqi_df_copy.groupby('month')['AQI'].mean()
    
    months = [str(m) for m in monthly_avg.index]
    x_pos = range(len(months))
    
    colors_monthly = []
    for aqi_val in monthly_avg.values:
        colors_monthly.append(get_aqi_grade(aqi_val)['color'])
    
    ax2.bar(x_pos, monthly_avg.values, color=colors_monthly, edgecolor='black')
    ax2.set_xlabel('月份')
    ax2.set_ylabel('平均 AQI')
    ax2.set_title(f'{station_name}站点 - 月度 AQI 均值', fontsize=14, fontweight='bold')
    
    if len(months) > 24:
        tick_positions = range(0, len(months), 3)
        tick_labels = [months[i] for i in tick_positions]
        ax2.set_xticks(tick_positions)
        ax2.set_xticklabels(tick_labels)
    
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{station_name}_AQI时间趋势图.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def plot_station_comparison(all_stations_data, output_dir):
    station_stats = []
    
    for station, data in all_stations_data.items():
        if data is not None and 'AQI' in data.columns:
            stats = {
                'station': station,
                'station_name': dic.get(station, station),
                'avg_aqi': data['AQI'].mean(skipna=True),
                'median_aqi': data['AQI'].median(skipna=True),
                'max_aqi': data['AQI'].max(skipna=True),
                'min_aqi': data['AQI'].min(skipna=True),
                'good_days': len(data[data['Level'] <= 1]),
                'total_days': len(data),
                'good_ratio': len(data[data['Level'] <= 1]) / len(data) * 100
            }
            station_stats.append(stats)
    
    if not station_stats:
        return None
    
    stats_df = pd.DataFrame(station_stats)
    stats_df = stats_df.sort_values('avg_aqi', ascending=False)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 14))
    
    ax1 = axes[0]
    x_pos = range(len(stats_df))
    colors = [get_aqi_grade(aqi)['color'] for aqi in stats_df['avg_aqi']]
    
    bars = ax1.bar(x_pos, stats_df['avg_aqi'], color=colors, edgecolor='black')
    
    for bar, val in zip(bars, stats_df['avg_aqi']):
        ax1.text(bar.get_x() + bar.get_width()/2., val,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    ax1.set_xlabel('监测站点')
    ax1.set_ylabel('平均 AQI')
    ax1.set_title('各站点平均 AQI 对比 (由高到低)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(stats_df['station_name'], rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    ax2 = axes[1]
    x_pos2 = range(len(stats_df))
    
    good_ratios = stats_df['good_ratio'].values
    bad_ratios = 100 - good_ratios
    
    ax2.bar(x_pos2, good_ratios, label='优良天数占比', color='#00e400', edgecolor='black', alpha=0.7)
    ax2.bar(x_pos2, bad_ratios, bottom=good_ratios, label='污染天数占比', color='#ff0000', edgecolor='black', alpha=0.5)
    
    for i, (good, bad) in enumerate(zip(good_ratios, bad_ratios)):
        ax2.text(i, good/2, f'{good:.1f}%', ha='center', va='center', fontsize=8, color='black')
        ax2.text(i, good + bad/2, f'{bad:.1f}%', ha='center', va='center', fontsize=8, color='white')
    
    ax2.set_xlabel('监测站点')
    ax2.set_ylabel('占比 (%)')
    ax2.set_title('各站点优良/污染天数占比对比', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos2)
    ax2.set_xticklabels(stats_df['station_name'], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 105)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, '各站点AQI对比图.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path, stats_df


def generate_aqi_report(aqi_df, station, output_dir, all_stations_stats=None):
    station_name = dic.get(station, station)
    date_col = 'Date' if 'Date' in aqi_df.columns else 'date'
    
    total_days = len(aqi_df)
    valid_aqi = aqi_df['AQI'].dropna()
    
    avg_aqi = valid_aqi.mean()
    median_aqi = valid_aqi.median()
    max_aqi = valid_aqi.max()
    min_aqi = valid_aqi.min()
    
    category_counts = aqi_df['Category'].value_counts().reindex(AQI_LABELS, fill_value=0)
    
    primary_pollutants = aqi_df['PrimaryPollutant'].value_counts()
    
    report_lines = [
        "=" * 70,
        f"AQI 计算与等级分析报告 - {station_name}站点",
        "=" * 70,
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "一、数据概况",
        "-" * 70,
        f"数据时间范围: {aqi_df[date_col].min()} 至 {aqi_df[date_col].max()}",
        f"总天数: {total_days} 天",
        f"有效 AQI 数据: {len(valid_aqi)} 天",
        "",
        "二、AQI 统计指标",
        "-" * 70,
        f"平均 AQI: {avg_aqi:.1f}",
        f"中位 AQI: {median_aqi:.1f}",
        f"最高 AQI: {max_aqi:.0f}",
        f"最低 AQI: {min_aqi:.0f}",
        "",
        "三、空气质量等级分布",
        "-" * 70,
        ""
    ]
    
    for label, count in zip(AQI_LABELS, category_counts.values):
        ratio = count / total_days * 100 if total_days > 0 else 0
        report_lines.append(f"{label}: {count} 天 ({ratio:.1f}%)")
    
    good_days = category_counts['优'] + category_counts['良']
    good_ratio = good_days / total_days * 100 if total_days > 0 else 0
    
    report_lines.extend([
        "",
        f"优良天数合计: {good_days} 天 ({good_ratio:.1f}%)",
        f"污染天数合计: {total_days - good_days} 天 ({100 - good_ratio:.1f}%)",
        "",
        "四、首要污染物分布",
        "-" * 70,
        ""
    ])
    
    for pollutant, count in primary_pollutants.items():
        if pollutant != '无':
            ratio = count / total_days * 100 if total_days > 0 else 0
            report_lines.append(f"{pollutant}: {count} 天 ({ratio:.1f}%)")
    
    if '无' in primary_pollutants.index:
        none_count = primary_pollutants['无']
        none_ratio = none_count / total_days * 100 if total_days > 0 else 0
        report_lines.append(f"无首要污染物 (AQI<=50): {none_count} 天 ({none_ratio:.1f}%)")
    
    report_lines.extend([
        "",
        "五、AQI 计算方法说明",
        "-" * 70,
        "",
        "本报告根据中国《环境空气质量指数（AQI）技术规定（HJ 633-2012）》计算：",
        "",
        "1. 分指数 (IAQI) 计算公式：",
        "   IAQI = (IAQI_Hi - IAQI_Lo) / (BP_Hi - BP_Lo) * (C - BP_Lo) + IAQI_Lo",
        "   其中：",
        "   - C: 污染物浓度",
        "   - BP_Hi, BP_Lo: 对应浓度限值",
        "   - IAQI_Hi, IAQI_Lo: 对应AQI限值",
        "",
        "2. 空气质量指数 (AQI)：",
        "   AQI = max(IAQI1, IAQI2, ..., IAQIn)",
        "",
        "3. 空气质量等级划分：",
        "   - 0-50:    一级, 优 (绿色)",
        "   - 51-100:  二级, 良 (黄色)",
        "   - 101-150: 三级, 轻度污染 (橙色)",
        "   - 151-200: 四级, 中度污染 (红色)",
        "   - 201-300: 五级, 重度污染 (紫色)",
        "   - 301-500: 六级, 严重污染 (褐红色)",
        "",
        "4. 数据说明：",
        "   - CO 单位转换: 原始数据可能为 ppb，按 1 ppm CO ≈ 1.16 mg/m³ 转换",
        "   - O3 使用日均浓度（标准应为8小时滑动平均最大值，此处简化处理）",
        "",
        "=" * 70,
        "报告结束",
        "=" * 70
    ])
    
    report_content = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, f'{station_name}_AQI分析报告.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return report_path


def run_aqi_analysis(station='Aotizhongxin', use_processed=True, output_dir='./output/aqi'):
    os.makedirs(output_dir, exist_ok=True)
    
    station_name = dic.get(station, station)
    print(f"\n正在处理 {station_name} 站点的 AQI 计算...")
    
    if use_processed:
        df = load_processed_station_data(station)
    else:
        df = load_station_data_with_meteo(station)
    
    if df is None:
        print(f"错误: 无法加载 {station} 站点的数据")
        return None
    
    aqi_df = calculate_daily_aqi(df, use_processed=use_processed)
    
    dist_path = plot_aqi_distribution(aqi_df, station, output_dir)
    print(f"  AQI等级分布图已保存: {dist_path}")
    
    ts_path = plot_aqi_time_series(aqi_df, station, output_dir)
    print(f"  AQI时间趋势图已保存: {ts_path}")
    
    report_path = generate_aqi_report(aqi_df, station, output_dir)
    print(f"  AQI分析报告已保存: {report_path}")
    
    return {
        'aqi_data': aqi_df,
        'distribution_plot': dist_path,
        'timeseries_plot': ts_path,
        'report': report_path
    }


def run_multi_station_comparison(stations=None, output_dir='./output/aqi'):
    if stations is None:
        stations = Cities
    
    all_results = {}
    
    print("\n正在进行多站点 AQI 对比分析...")
    
    for station in stations:
        df = load_processed_station_data(station)
        if df is not None:
            aqi_df = calculate_daily_aqi(df, use_processed=True)
            all_results[station] = aqi_df
    
    if all_results:
        comp_path, stats_df = plot_station_comparison(all_results, output_dir)
        if comp_path:
            print(f"  各站点AQI对比图已保存: {comp_path}")
            
            stats_path = os.path.join(output_dir, '各站点AQI统计数据.csv')
            stats_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
            print(f"  各站点AQI统计数据已保存: {stats_path}")
            
            return comp_path, stats_df
    
    return None, None


if __name__ == '__main__':
    print("=" * 60)
    print("AQI 计算和等级分析模块")
    print("=" * 60)
    
    target_station = 'Aotizhongxin'
    print(f"\n目标站点: {dic.get(target_station, target_station)}")
    
    results = run_aqi_analysis(station=target_station)
    
    if results:
        print("\n正在生成多站点对比图...")
        run_multi_station_comparison()
        
        print("\n" + "=" * 60)
        print("AQI 分析完成!")
        print("=" * 60)
