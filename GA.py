from __future__ import annotations

from tqdm import tqdm

import Metrica_IO as mio
import Metrica_Viz as mviz
import Metrica_Velocities as mvel
import Metrica_PitchControl as mpc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import math
import json

from typing import TypeVar, List, Dict
from random import choices, random, randrange, shuffle, sample
from heapq import nlargest
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime

from multiprocessing import Pool, cpu_count
import itertools
from scipy.ndimage import zoom

w = 68
h = 106

class xG_xA:
    
    def __init__(self, phase: int):
        self.init_PitchRisk(phase)
        self.make_xG()
        self.make_xA()

    # 座標から距離に変換
    def DISTANCE(self, x, y):
        return np.sqrt(x**2 + abs(y)**2)

    # 座標から角度に変換
    def ANGLE(self, x, y):
        angle = np.arctan(7.32 * x / (x**2 + abs(y)**2 - (7.32 / 2)**2))
        if angle < 0:
            angle += np.pi
        return angle

    # 座標からxGを算出
    def xG(self, x, y):
        distance = self.DISTANCE(x, y)
        angle = self.ANGLE(x, y)

        if (distance < 7.32 / 2) & (angle == 0):
            angle += np.pi
        z = 4.03 - 2.53 * angle - 0.12 * distance - 0.11 * distance * angle + 0.0069 * distance**2
        return 1 / (1 + np.exp(z))

    # xGの配列作成
    def make_xG(self):
        xG_array = np.zeros((w, h))

        for i in range(w):
            for j in range(h):
                k = abs(i - w / 2)
                xG_array[i, j] = self.xG(j, k)

        self.xG_array = xG_array

    # 座標からxAを算出
    def xA(self, x, y):
        G = self.xG(x, y)
        x = x / 106 * 100
        y = y / 68 * 100

        x = (x - 51.7902432) / math.sqrt(560.359953)
        y = (y - 25.2317529) / math.sqrt(194.295050)
        G = (G - 0.00675608983) / math.sqrt(0.0014388397)

        z = -8.67108158 - 1.85487057 * x - 0.43115795 * y - 0.25692468 * G + 0.19006112 * x * y + 0.25620965 * x**2 - 0.1446175 * y**2
        return 1 / (1 + np.exp(-z))

    # xAの配列作成
    def make_xA(self):
        xA_array = np.zeros((w, h))

        for i in range(w):
            for j in range(h):
                k = abs(i - w / 2)
                xA_array[i, j] = self.xA(j, k)

        self.xA_array = xA_array

    # 初期化
    def init_PitchRisk(self, phase):
        DATADIR = r'./data'  # Metrica Sports Sample Data の data フォルダへのパス

        game_id = 2

        events = mio.read_event_data(DATADIR, game_id)
        tracking_home = mio.tracking_data(DATADIR, game_id, 'Home')
        tracking_away = mio.tracking_data(DATADIR, game_id, 'Away')

        tracking_home = mio.to_metric_coordinates(tracking_home)
        tracking_away = mio.to_metric_coordinates(tracking_away)
        events = mio.to_metric_coordinates(events)

        tracking_home, tracking_away, events = mio.to_single_playing_direction(tracking_home, tracking_away, events)

        tracking_home = mvel.calc_player_velocities(tracking_home, smoothing=True, filter_='moving_average')
        tracking_away = mvel.calc_player_velocities(tracking_away, smoothing=True, filter_='moving_average')
        
        self.event = events.loc[phase]
        pass_frame = self.event['Start Frame']
        self.tracking_home = tracking_home.loc[pass_frame].copy()
        self.tracking_away = tracking_away.loc[pass_frame].copy()

        self.params = mpc.default_model_params(3)
        self.GK_numbers = [mio.find_goalkeeper(tracking_home), mio.find_goalkeeper(tracking_away)]


# 初期個体生成
def make_initial_chrom(n):
    dist: List[float] = [3 * random() for i in range(11)]
    arg: List[float] = [np.pi * 2 * random() for i in range(11)]

    delta = np.column_stack((dist, arg))
    return delta

# 評価基準の関数
def get_fitness(chrom, data):
    val = SUM_PitchRisk(chrom, data)
    return 1 / (val + 1)

# Pitch Risk算出関数 (GA探索用に n_grid_cells_x をデフォルト50に軽量化)
def SUM_PitchRisk(chrom, data, n_grid_cells_x=50):

    # 1. 低解像度でPPCFを高速計算
    PPCF = mpc.PitchControl_for_GA(
        data.event, data.tracking_home, data.tracking_away, 
        data.params, data.GK_numbers, chrom, 
        field_dimen=(106., 68.), n_grid_cells_x=n_grid_cells_x
    )

    # 2. PPCFの出力グリッドサイズ (ny, nx) に合わせて xG / xA 配列をリサイズ
    ny, nx = PPCF.shape
    xG_array = data.xG_array
    xA_array = data.xA_array

    zoom_y = ny / xG_array.shape[0]
    zoom_x = nx / xG_array.shape[1]
    
    xG_resized = zoom(xG_array, (zoom_y, zoom_x), order=1)
    xA_resized = zoom(xA_array, (zoom_y, zoom_x), order=1)

    # アウェイチーム攻撃時の方向反転
    if data.event.Team == 'Away':
        xG_resized = np.rot90(xG_resized, 2)
        xA_resized = np.rot90(xA_resized, 2)

    new = PPCF * xG_resized + PPCF * xA_resized * 10
    SUM = np.sum(new)
    
    # ★ 解像度差による数値ズレを解消するスケーリング補正
    # 元の 106x68 (7,208マス) と現在の (nx * ny) マス数の比率を計算して掛ける
    original_cell_count = 106 * 68
    current_cell_count = nx * ny
    scale_factor = original_cell_count / current_cell_count
    
    return SUM * scale_factor

# 並列処理用
def get_fitness_wrapper(args):
    return get_fitness(*args)

# 選択・交差・突然変異処理
def exec_roulette_wheel_selection(chroms, LIST):
    selected_chromosomes = choices(chroms, weights=LIST, k=2)
    return selected_chromosomes

def exec_tournament_selection(chroms, LIST, population):
    index = sample(range(population), k=int(population / 2))
    
    first = -1
    second = -1
    for i in index:
        if first < 0:
            first = i
            continue
            
        if LIST[first] < LIST[i]:
            second = first
            first = i
            continue
            
        if second < 0:
            second = i
            continue
        
        if LIST[second] < LIST[i]:
            second = i
            continue
    
    return [chroms[first], chroms[second]]

def make_next_chroms(parents, c_p, m_p):
    rand_val = random()
    next_chroms = parents
    
    if rand_val < c_p:
        next_chroms = crossover(parents)
    
    for i in range(len(next_chroms)):
        rand_val = random()
        if rand_val < m_p:
            next_chroms[i] = mutate(next_chroms[i])
            
    return next_chroms

def crossover(parents):
    child_1 = parents[0].copy()
    child_2 = parents[1].copy()

    target_list = sample(range(11), k=5)

    for target in target_list:
        child_1[target] = parents[1][target]
        child_2[target] = parents[0][target]

    result_chromosomes = [child_1, child_2]
    return result_chromosomes

def mutate(chrom):
    target_list = sample(range(11), k=int(6 * random()))
    for target in target_list:
        d: float = 3 * random()
        a: float = np.pi * 2 * random()
        chrom[target] = [d, a]
    return chrom

def exec_roulette_wheel_selection_wrapper(args):
    return exec_roulette_wheel_selection(*args)

def make_next_chroms_wrapper(args):
    return make_next_chroms(*args)