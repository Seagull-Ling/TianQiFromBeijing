#!/user/bin/env python3
# -*- coding: utf-8 -*-
'''
北京市空气质量数据分析 - 统一入口脚本
整合空气质量趋势预测、污染物相关性分析、AQI 计算与等级分析三个功能模块
'''

import os
import sys
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime

dic = {"Aotizhongxin": "奥体中心", "Changping": "昌平", "Dingling": "定陵", "Dongsi": "东四", "Guanyuan": "官园",
       "Gucheng": "古城", "Huairou": "怀柔", "Nongzhanguan": "农展馆", "Shunyi": "顺义", "Tiantan": "天坛", "Wanliu": "万柳",
       "Wanshouxigong": "万寿西宫"}

Cities = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
          "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]


def print_header():
    print("=" * 70)
    print("    北京市空气质量数据分析系统 v2.0")
    print("=" * 70)
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


def print_menu():
    print("\n" + "=" * 70)
    print("功能菜单")
    print("=" * 70)
    print("  1. 空气质量趋势预测 (PM2.5, PM10 等)")
    print("  2. 污染物相关性分析")
    print("  3. AQI 计算与等级分析")
    print("  4. 运行全部分析")
    print("  0. 退出")
    print("=" * 70)


def run_trend_prediction(station='Aotizhongxin', columns=None, forecast_days=30):
    from trend_prediction import run_trend_prediction
    
    if columns is None:
        columns = ['PM25', 'PM10']
    
    print("\n" + "-" * 70)
    print("【模块一】空气质量趋势预测")
    print("-" * 70)
    print(f"目标站点: {dic.get(station, station)}")
    print(f"预测指标: {', '.join(columns)}")
    print(f"预测天数: {forecast_days} 天")
    print()
    
    results = run_trend_prediction(
        station=station,
        columns=columns,
        forecast_days=forecast_days
    )
    
    return results


def run_correlation_analysis(station='Aotizhongxin'):
    from correlation_analysis import run_correlation_analysis
    
    print("\n" + "-" * 70)
    print("【模块二】污染物相关性分析")
    print("-" * 70)
    print(f"目标站点: {dic.get(station, station)}")
    print()
    
    results = run_correlation_analysis(station=station)
    
    return results


def run_aqi_analysis(station='Aotizhongxin', run_comparison=True):
    from aqi_analysis import run_aqi_analysis, run_multi_station_comparison
    
    print("\n" + "-" * 70)
    print("【模块三】AQI 计算与等级分析")
    print("-" * 70)
    print(f"目标站点: {dic.get(station, station)}")
    print()
    
    results = run_aqi_analysis(station=station)
    
    if run_comparison:
        print("\n正在生成多站点 AQI 对比图...")
        run_multi_station_comparison()
    
    return results


def run_all_analysis(station='Aotizhongxin'):
    print("\n" + "=" * 70)
    print("正在运行全部分析模块...")
    print("=" * 70)
    
    results = {}
    
    results['prediction'] = run_trend_prediction(station=station)
    results['correlation'] = run_correlation_analysis(station=station)
    results['aqi'] = run_aqi_analysis(station=station)
    
    return results


def get_station_choice():
    print("\n" + "-" * 70)
    print("选择监测站点")
    print("-" * 70)
    for i, (en_name, cn_name) in enumerate(dic.items(), 1):
        print(f"  {i}. {cn_name} ({en_name})")
    print(f"  0. 默认 (奥体中心 Aotizhongxin)")
    print("-" * 70)
    
    try:
        choice = input("\n请选择站点 (输入数字): ").strip()
        if choice == '0' or choice == '':
            return 'Aotizhongxin'
        
        idx = int(choice) - 1
        if 0 <= idx < len(Cities):
            return Cities[idx]
        else:
            print("无效选择，使用默认站点")
            return 'Aotizhongxin'
    except:
        print("无效输入，使用默认站点")
        return 'Aotizhongxin'


def main():
    print_header()
    
    if len(sys.argv) > 1:
        station = sys.argv[1] if len(sys.argv) > 1 else 'Aotizhongxin'
        mode = sys.argv[2] if len(sys.argv) > 2 else 'all'
        
        print(f"命令行模式: 站点={dic.get(station, station)}, 模式={mode}")
        
        if mode == 'prediction' or mode == '1':
            run_trend_prediction(station=station)
        elif mode == 'correlation' or mode == '2':
            run_correlation_analysis(station=station)
        elif mode == 'aqi' or mode == '3':
            run_aqi_analysis(station=station)
        else:
            run_all_analysis(station=station)
        
        print("\n" + "=" * 70)
        print("全部分析完成!")
        print("=" * 70)
        return
    
    while True:
        print_menu()
        choice = input("\n请选择功能 (输入数字): ").strip()
        
        if choice == '0':
            print("\n感谢使用，再见!")
            break
        
        station = 'Aotizhongxin'
        if choice in ['1', '2', '3', '4']:
            station = get_station_choice()
        
        if choice == '1':
            run_trend_prediction(station=station)
        elif choice == '2':
            run_correlation_analysis(station=station)
        elif choice == '3':
            run_aqi_analysis(station=station)
        elif choice == '4':
            run_all_analysis(station=station)
        else:
            print("\n无效选择，请重新输入")
            continue
        
        print("\n" + "=" * 70)
        print("分析完成! 结果文件保存在 output 目录下")
        print("=" * 70)
        
        input("\n按回车键返回菜单...")


if __name__ == '__main__':
    main()
