"""
Misc. utility functions
"""

import logging  # 导入logging模块，用于日志记录
import os  # 导入os模块，用于操作系统交互

from pathlib import Path  # 导入Path类，用于路径操作

import numpy as np  # 导入numpy库，用于数值计算
import pandas as pd  # 导入pandas库，用于数据处理

from hydra.utils import get_original_cwd  # 导入get_original_cwd函数，用于获取原始工作目录
from omegaconf import OmegaConf  # 导入OmegaConf类，用于配置文件处理
from scipy import stats  # 导入stats模块，用于统计计算


def file_logger(name, level=logging.INFO):
   """
   returns a custom logger that logs to a file
   """
   logger = logging.getLogger(name)  # 获取一个自定义的日志记录器
   logger.setLevel(level)  # 设置日志记录器的日志级别

   # don't print to console (don't propagate to root logger)
   logger.propagate = False  # 不将日志传播到根日志记录器，避免在控制台打印

   # create a file handler
   handler = logging.FileHandler(f"{name}.csv", mode="w")  # 创建一个文件处理器，将日志写入文件
   handler.setLevel(level)  # 设置文件处理器的日志级别

   # add the handlers to the logger
   logger.addHandler(handler)  # 将文件处理器添加到日志记录器

   return logger  # 返回自定义的日志记录器


def read_all_yaml_cfgs(yaml_cfg_dir):
   """
   Read all yaml config files in a directory
   Returns a dictionary of configs keyed by the yaml filename
   """
   yaml_cfgs = {}  # 初始化一个空字典，用于存储配置文件
   yaml_cfg_files = os.listdir(yaml_cfg_dir)  # 获取目录中的所有文件列表
   for yaml_cfg_file in yaml_cfg_files:  # 遍历文件列表
       if not yaml_cfg_file.endswith((".yaml", ".yml")):  # 检查文件是否为yaml或yml格式
           continue  # 如果不是，则跳过
       yaml_cfg_path = os.path.join(yaml_cfg_dir, yaml_cfg_file)  # 构建文件的完整路径
       yaml_cfg = OmegaConf.load(yaml_cfg_path)  # 加载yaml配置文件
       yaml_cfg_name = Path(yaml_cfg_path).stem  # 获取文件名（不带扩展名）
       yaml_cfgs[yaml_cfg_name] = yaml_cfg  # 将配置文件存储到字典中，键为文件名
   return yaml_cfgs  # 返回包含所有配置文件的字典


def get_statistics(values, statistics=None):
   """
   Compute statistics for a metric
   """
   if statistics is None:
       statistics = ["mean",  # 如果statistics参数为空，则设置默认的统计指标列表
                     "std",
                     "min",
                     "max",
                     "median",
                     "p50",
                     "p90",
                     "p95",
                     "p99",
                     "p999",
                     "geomean"]
   results = {}  # 初始化一个空字典，用于存储统计结果
   if "mean" in statistics:
       results["mean"] = np.mean(values)  # 计算均值
   if "std" in statistics:
       results["std"] = np.std(values)  # 计算标准差
   if "min" in statistics:
       results["min"] = np.min(values)  # 计算最小值
   if "max" in statistics:
       results["max"] = np.max(values)  # 计算最大值
   if "median" in statistics:
       results["median"] = np.median(values)  # 计算中位数
   if "p50" in statistics:
       results["p50"] = np.percentile(values, 50)  # 计算第50百分位数
   if "p90" in statistics:
       results["p90"] = np.percentile(values, 90)  # 计算第90百分位数
   if "p95" in statistics:
       results["p95"] = np.percentile(values, 95)  # 计算第95百分位数
   if "p99" in statistics:
       results["p99"] = np.percentile(values, 99)  # 计算第99百分位数
   if "p999" in statistics:
       results["p999"] = np.percentile(values, 99.9)  # 计算第99.9百分位数
   if "geomean" in statistics:
       results["geomean"] = stats.gmean(values)  # 计算几何平均数
   return results  # 返回包含统计结果的字典


def save_dict_as_csv(d, filename):
   dirname = os.path.dirname(filename)  # 获取文件所在的目录
   if dirname != "":
       os.makedirs(dirname, exist_ok=True)  # 如果目录不存在，则创建目录
   df = pd.DataFrame(d)  # 将字典转换为DataFrame
   df.to_csv(filename, index=False)  # 将DataFrame保存为CSV文件，不包含索引