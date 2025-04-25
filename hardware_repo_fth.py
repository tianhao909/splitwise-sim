import logging
import os

from hydra.utils import instantiate  # 导入hydra的实例化工具

import utils  # 导入utils模块

# needed by hydra instantiate  # 用于hydra实例化
import processor  # 导入processor模块
import interconnect  # 导入interconnect模块

hardware_repo = None  # 初始化硬件仓库为None

class HardwareRepo():
   """
   Repository of all hardware configs for dynamic instantiation.
   硬件配置的仓库，用于动态实例化。
   """
   def __init__(self,
                processors_path,
                interconnects_path,
                skus_path):
       global hardware_repo  # 声明使用全局变量hardware_repo
       hardware_repo = self  # 将当前实例赋值给全局变量hardware_repo
       self.processor_configs = self.get_processor_configs(processors_path)  # 获取处理器配置
       self.sku_configs = self.get_sku_configs(skus_path)  # 获取SKU配置
       self.interconnect_configs = self.get_interconnect_configs(interconnects_path)  # 获取互连配置

   def get_sku_configs(self, skus_path):
       return utils.read_all_yaml_cfgs(skus_path)  # 读取所有SKU的yaml配置文件

   def get_processor_configs(self, processors_path):
       return utils.read_all_yaml_cfgs(processors_path)  # 读取所有处理器的yaml配置文件

   def get_interconnect_configs(self, interconnects_path):
       return utils.read_all_yaml_cfgs(interconnects_path)  # 读取所有互连的yaml配置文件

   def get_processor(self, processor_name):
       cfg = self.processor_configs[processor_name]  # 获取指定处理器的配置
       return instantiate(cfg)  # 实例化处理器

   def get_interconnect(self, interconnect_name):
       cfg = self.interconnect_configs[interconnect_name]  # 获取指定互连的配置
       return instantiate(cfg)  # 实例化互连

   def get_sku_config(self, sku_name):
       return self.sku_configs[sku_name]  # 获取指定SKU的配置


get_processor = lambda *args,**kwargs: hardware_repo.get_processor(*args, **kwargs)  # 获取处理器的快捷方式
get_interconnect = lambda *args,**kwargs: hardware_repo.get_interconnect(*args, **kwargs)  # 获取互连的快捷方式
get_sku_config = lambda *args,**kwargs: hardware_repo.get_sku_config(*args, **kwargs)  # 获取SKU配置的快捷方式