#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
北京市空气质量数据分析 - FastAPI Web仪表板
作者：基于原有项目扩展
功能：交互式可视化应用，支持时间范围、站点、污染物类型选择
"""

import os
import sys
from pathlib import Path
from typing import Optional, List
from datetime import datetime, date
from contextlib import asynccontextmanager

import pandas as pd
import numpy as np
from fastapi import FastAPI, Request, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import json
import io

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

STATION_NAMES_CN = {
    "Aotizhongxin": "奥体中心",
    "Changping": "昌平",
    "Dingling": "定陵",
    "Dongsi": "东四",
    "Guanyuan": "官园",
    "Gucheng": "古城",
    "Huairou": "怀柔",
    "Nongzhanguan": "农展馆",
    "Shunyi": "顺义",
    "Tiantan": "天坛",
    "Wanliu": "万柳",
    "Wanshouxigong": "万寿西宫"
}

POLLUTANTS = ["PM25", "PM10", "SO2", "NO2", "CO", "O3"]
POLLUTANT_NAMES = {
    "PM25": "PM2.5",
    "PM10": "PM10",
    "SO2": "SO2",
    "NO2": "NO2",
    "CO": "CO",
    "O3": "O3"
}

POLLUTANT_UNITS = {
    "PM25": "μg/m³",
    "PM10": "μg/m³",
    "SO2": "μg/m³",
    "NO2": "μg/m³",
    "CO": "μg/m³",
    "O3": "μg/m³"
}

YEARS = ["2013", "2014", "2015", "2016", "2017"]
STATIONS = list(STATION_NAMES_CN.keys())

station_coords = None
data_cache = {}


def load_station_coordinates():
    """加载监测点经纬度数据"""
    global station_coords
    coords_file = DATA_DIR / "station_coordinates.csv"
    if coords_file.exists():
        station_coords = pd.read_csv(coords_file)
        station_coords_dict = {}
        for _, row in station_coords.iterrows():
            station_coords_dict[row['station_code']] = {
                'name': row['station_name'],
                'district': row['district'],
                'latitude': row['latitude'],
                'longitude': row['longitude']
            }
        return station_coords_dict
    return {}


def load_station_data(station: str, year: str):
    """加载单个站点单年份的数据"""
    cache_key = f"{station}_{year}"
    if cache_key in data_cache:
        return data_cache[cache_key]
    
    file_path = DATA_DIR / station / f"{station}_{year}.csv"
    if not file_path.exists():
        return None
    
    df = pd.read_csv(
        file_path, 
        header=None,
        names=["Date", "PM25", "PM10", "SO2", "NO2", "CO", "O3"]
    )
    
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    data_cache[cache_key] = df
    return df


def load_all_stations_data(year: str):
    """加载所有站点单年份的数据"""
    all_data = []
    for station in STATIONS:
        df = load_station_data(station, year)
        if df is not None:
            df['station'] = station
            df['station_name'] = STATION_NAMES_CN[station]
            all_data.append(df)
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return None


def filter_by_date_range(df, start_date: str, end_date: str):
    """按日期范围过滤数据"""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    return df[(df['Date'] >= start) & (df['Date'] <= end)]


def calculate_statistics(df, pollutant: str):
    """计算统计指标"""
    if df is None or df.empty:
        return None
    
    data = df[pollutant].dropna()
    if data.empty:
        return None
    
    return {
        'mean': round(float(data.mean()), 2),
        'median': round(float(data.median()), 2),
        'std': round(float(data.std()), 2),
        'min': round(float(data.min()), 2),
        'max': round(float(data.max()), 2),
        'count': int(data.count())
    }


def get_quarterly_data(df, pollutant: str):
    """获取季度数据用于箱形图"""
    if df is None or df.empty:
        return None
    
    df = df.copy()
    df['quarter'] = df['Date'].dt.quarter
    
    quarters = {1: '第一季度', 2: '第二季度', 3: '第三季度', 4: '第四季度'}
    result = {}
    
    for q in sorted(df['quarter'].unique()):
        q_data = df[df['quarter'] == q][pollutant].dropna().tolist()
        if q_data:
            result[quarters[q]] = q_data
    
    return result


def get_monthly_avg(df, pollutant: str):
    """获取月均数据"""
    if df is None or df.empty:
        return None
    
    df = df.copy()
    df['month'] = df['Date'].dt.month
    
    monthly = df.groupby('month')[pollutant].mean()
    result = {int(m): round(float(v), 2) for m, v in monthly.items()}
    
    return result


def calculate_heatmap_data(df, pollutant: str):
    """计算日历热力图数据"""
    if df is None or df.empty:
        return None
    
    result = []
    for _, row in df.iterrows():
        date_str = row['Date'].strftime('%Y-%m-%d')
        value = int(row[pollutant]) if pd.notna(row[pollutant]) else 0
        result.append([date_str, value])
    
    return result


def calculate_station_heatmap_data(year: str, pollutant: str, start_date: str = None, end_date: str = None):
    """计算站点热力图数据"""
    all_data = load_all_stations_data(year)
    if all_data is None:
        return None
    
    if start_date and end_date:
        all_data = filter_by_date_range(all_data, start_date, end_date)
    
    station_stats = all_data.groupby('station')[pollutant].agg(['mean', 'max', 'min', 'std']).reset_index()
    
    coords_dict = load_station_coordinates()
    
    result = []
    for _, row in station_stats.iterrows():
        station = row['station']
        if station in coords_dict:
            coord = coords_dict[station]
            result.append({
                'station': station,
                'station_name': STATION_NAMES_CN.get(station, station),
                'district': coord['district'],
                'latitude': coord['latitude'],
                'longitude': coord['longitude'],
                'mean': round(float(row['mean']), 2),
                'max': round(float(row['max']), 2),
                'min': round(float(row['min']), 2),
                'std': round(float(row['std']), 2)
            })
    
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    load_station_coordinates()
    yield
    data_cache.clear()


app = FastAPI(
    title="北京市空气质量数据分析仪表板",
    description="交互式空气质量数据分析应用",
    version="2.0.0",
    lifespan=lifespan
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class FilterParams(BaseModel):
    stations: Optional[List[str]] = None
    year: str = "2016"
    pollutant: str = "PM25"
    start_date: Optional[str] = None
    end_date: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页"""
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "stations": STATIONS,
            "station_names": STATION_NAMES_CN,
            "pollutants": POLLUTANTS,
            "pollutant_names": POLLUTANT_NAMES,
            "years": YEARS
        }
    )


@app.get("/api/stations")
async def get_stations():
    """获取所有监测站点信息"""
    coords_dict = load_station_coordinates()
    result = []
    for station in STATIONS:
        info = {
            "code": station,
            "name": STATION_NAMES_CN.get(station, station)
        }
        if station in coords_dict:
            info.update(coords_dict[station])
        result.append(info)
    return JSONResponse(content=result)


@app.get("/api/pollutants")
async def get_pollutants():
    """获取所有污染物信息"""
    result = []
    for p in POLLUTANTS:
        result.append({
            "code": p,
            "name": POLLUTANT_NAMES.get(p, p),
            "unit": POLLUTANT_UNITS.get(p, "")
        })
    return JSONResponse(content=result)


@app.get("/api/years")
async def get_years():
    """获取所有可用年份"""
    return JSONResponse(content=YEARS)


@app.get("/api/station/{station}/{year}")
async def get_station_year_data(
    station: str,
    year: str,
    pollutant: str = "PM25",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """获取指定站点指定年份的数据"""
    if station not in STATIONS:
        raise HTTPException(status_code=400, detail=f"无效的站点: {station}")
    if year not in YEARS:
        raise HTTPException(status_code=400, detail=f"无效的年份: {year}")
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=400, detail=f"无效的污染物: {pollutant}")
    
    df = load_station_data(station, year)
    if df is None:
        raise HTTPException(status_code=404, detail=f"未找到站点 {station} 的 {year} 年数据")
    
    if start_date and end_date:
        df = filter_by_date_range(df, start_date, end_date)
    
    stats = calculate_statistics(df, pollutant)
    quarterly = get_quarterly_data(df, pollutant)
    monthly = get_monthly_avg(df, pollutant)
    heatmap_data = calculate_heatmap_data(df, pollutant)
    
    daily_data = []
    for _, row in df.iterrows():
        daily_data.append({
            "date": row['Date'].strftime('%Y-%m-%d'),
            "value": int(row[pollutant]) if pd.notna(row[pollutant]) else None
        })
    
    return JSONResponse(content={
        "station": station,
        "station_name": STATION_NAMES_CN.get(station, station),
        "year": year,
        "pollutant": pollutant,
        "pollutant_name": POLLUTANT_NAMES.get(pollutant, pollutant),
        "unit": POLLUTANT_UNITS.get(pollutant, ""),
        "statistics": stats,
        "quarterly_data": quarterly,
        "monthly_avg": monthly,
        "heatmap_data": heatmap_data,
        "daily_data": daily_data,
        "date_range": {
            "start": df['Date'].min().strftime('%Y-%m-%d') if not df.empty else None,
            "end": df['Date'].max().strftime('%Y-%m-%d') if not df.empty else None
        }
    })


@app.get("/api/compare")
async def get_comparison_data(
    stations: List[str] = Query(None),
    year: str = "2016",
    pollutant: str = "PM25",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """获取多站点对比数据"""
    if stations is None or len(stations) == 0:
        stations = STATIONS[:3]
    
    if year not in YEARS:
        raise HTTPException(status_code=400, detail=f"无效的年份: {year}")
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=400, detail=f"无效的污染物: {pollutant}")
    
    result = {
        "year": year,
        "pollutant": pollutant,
        "pollutant_name": POLLUTANT_NAMES.get(pollutant, pollutant),
        "stations": []
    }
    
    all_monthly = {}
    
    for station in stations:
        if station not in STATIONS:
            continue
        
        df = load_station_data(station, year)
        if df is None:
            continue
        
        if start_date and end_date:
            df = filter_by_date_range(df, start_date, end_date)
        
        stats = calculate_statistics(df, pollutant)
        monthly = get_monthly_avg(df, pollutant)
        
        station_data = {
            "code": station,
            "name": STATION_NAMES_CN.get(station, station),
            "statistics": stats
        }
        
        result["stations"].append(station_data)
        
        if monthly:
            for m, v in monthly.items():
                if m not in all_monthly:
                    all_monthly[m] = {}
                all_monthly[m][station] = v
    
    result["monthly_comparison"] = all_monthly
    
    return JSONResponse(content=result)


@app.get("/api/map")
async def get_map_data(
    year: str = "2016",
    pollutant: str = "PM25",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """获取地图数据"""
    if year not in YEARS:
        raise HTTPException(status_code=400, detail=f"无效的年份: {year}")
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=400, detail=f"无效的污染物: {pollutant}")
    
    heatmap_data = calculate_station_heatmap_data(year, pollutant, start_date, end_date)
    
    if heatmap_data is None:
        raise HTTPException(status_code=404, detail="未找到数据")
    
    coords_dict = load_station_coordinates()
    
    beijing_center = {
        "latitude": 39.9042,
        "longitude": 116.4074
    }
    
    all_values = [d['mean'] for d in heatmap_data]
    value_range = {
        "min": min(all_values) if all_values else 0,
        "max": max(all_values) if all_values else 100
    }
    
    return JSONResponse(content={
        "year": year,
        "pollutant": pollutant,
        "pollutant_name": POLLUTANT_NAMES.get(pollutant, pollutant),
        "unit": POLLUTANT_UNITS.get(pollutant, ""),
        "center": beijing_center,
        "value_range": value_range,
        "stations": heatmap_data
    })


@app.get("/api/export/{station}/{year}")
async def export_data(
    station: str,
    year: str,
    pollutant: str = "PM25",
    format: str = "csv",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """导出数据"""
    if station not in STATIONS:
        raise HTTPException(status_code=400, detail=f"无效的站点: {station}")
    if year not in YEARS:
        raise HTTPException(status_code=400, detail=f"无效的年份: {year}")
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=400, detail=f"无效的污染物: {pollutant}")
    
    df = load_station_data(station, year)
    if df is None:
        raise HTTPException(status_code=404, detail=f"未找到站点 {station} 的 {year} 年数据")
    
    if start_date and end_date:
        df = filter_by_date_range(df, start_date, end_date)
    
    export_df = df[['Date', pollutant]].copy()
    export_df['Date'] = export_df['Date'].dt.strftime('%Y-%m-%d')
    export_df.columns = ['日期', POLLUTANT_NAMES.get(pollutant, pollutant)]
    
    export_dir = BASE_DIR / "exports"
    export_dir.mkdir(exist_ok=True)
    
    filename = f"{STATION_NAMES_CN.get(station, station)}_{year}_{pollutant}"
    
    if format.lower() == "csv":
        filepath = export_dir / f"{filename}.csv"
        export_df.to_csv(filepath, index=False, encoding='utf-8-sig')
        return FileResponse(
            str(filepath),
            media_type="text/csv",
            filename=f"{filename}.csv"
        )
    elif format.lower() == "json":
        filepath = export_dir / f"{filename}.json"
        export_df.to_json(filepath, orient='records', force_ascii=False)
        return FileResponse(
            str(filepath),
            media_type="application/json",
            filename=f"{filename}.json"
        )
    elif format.lower() == "excel":
        filepath = export_dir / f"{filename}.xlsx"
        export_df.to_excel(filepath, index=False)
        return FileResponse(
            str(filepath),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=f"{filename}.xlsx"
        )
    else:
        raise HTTPException(status_code=400, detail=f"不支持的导出格式: {format}")


@app.get("/api/distribution")
async def get_distribution_data(
    year: str = "2016",
    pollutant: str = "PM25",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """获取污染分布热力图数据"""
    if year not in YEARS:
        raise HTTPException(status_code=400, detail=f"无效的年份: {year}")
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=400, detail=f"无效的污染物: {pollutant}")
    
    all_data = load_all_stations_data(year)
    if all_data is None:
        raise HTTPException(status_code=404, detail="未找到数据")
    
    if start_date and end_date:
        all_data = filter_by_date_range(all_data, start_date, end_date)
    
    station_stats = all_data.groupby('station')[pollutant].agg(['mean', 'max', 'min', 'median']).reset_index()
    
    coords_dict = load_station_coordinates()
    
    heatmap_points = []
    station_info = []
    
    for _, row in station_stats.iterrows():
        station = row['station']
        if station in coords_dict:
            coord = coords_dict[station]
            heatmap_points.append([
                coord['longitude'],
                coord['latitude'],
                float(row['mean'])
            ])
            station_info.append({
                "station": station,
                "station_name": STATION_NAMES_CN.get(station, station),
                "district": coord['district'],
                "latitude": coord['latitude'],
                "longitude": coord['longitude'],
                "mean": round(float(row['mean']), 2),
                "max": round(float(row['max']), 2),
                "min": round(float(row['min']), 2),
                "median": round(float(row['median']), 2)
            })
    
    all_values = [s['mean'] for s in station_info]
    
    return JSONResponse(content={
        "year": year,
        "pollutant": pollutant,
        "pollutant_name": POLLUTANT_NAMES.get(pollutant, pollutant),
        "unit": POLLUTANT_UNITS.get(pollutant, ""),
        "center": {
            "latitude": 39.9042,
            "longitude": 116.4074
        },
        "value_range": {
            "min": min(all_values) if all_values else 0,
            "max": max(all_values) if all_values else 100
        },
        "heatmap_points": heatmap_points,
        "stations": station_info
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
