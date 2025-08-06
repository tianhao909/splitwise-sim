import logging
import os

from hydra.utils import instantiate  # 导入hydra的实例化工具

import utils  # 导入utils模块

# needed by hydra instantiate  # 用于hydra实例化
import allocator  # 导入allocator模块
import scheduler  # 导入scheduler模块

orchestrator_repo = None  # 初始化orchestrator_repo为None

class OrchestratorRepo():
   """
   Repository of all orchestrator configs (Schedulers and Allocators).
   """
   def __init__(self,
                allocators_path,  # 分配器配置文件路径
                schedulers_path):  # 调度器配置文件路径
       global orchestrator_repo  # 声明全局变量orchestrator_repo
       orchestrator_repo = self  # 将全局变量orchestrator_repo设置为当前实例
       self.allocator_configs = self.get_allocator_configs(allocators_path)  # 获取分配器配置
       self.scheduler_configs = self.get_scheduler_configs(schedulers_path)  # 获取调度器配置

   def get_allocator_configs(self, allocators_path):
       return utils.read_all_yaml_cfgs(allocators_path)  # 读取所有分配器配置文件

   def get_scheduler_configs(self, schedulers_path):
       return utils.read_all_yaml_cfgs(schedulers_path)  # 读取所有调度器配置文件

   def get_allocator(self, allocator_name, application, arbiter, debug, **kwargs):
       cfg = self.allocator_configs[allocator_name]  # 获取指定名称的分配器配置
       return instantiate(cfg,  # 实例化分配器
                          application=application,  # 应用程序
                          arbiter=arbiter,  # 裁决者
                          debug=debug)  # 调试模式

   def get_scheduler(self, scheduler_name, application, router, debug, **kwargs):
       cfg = self.scheduler_configs[scheduler_name]  # 获取指定名称的调度器配置
       return instantiate(cfg,  # 实例化调度器
                          application=application,  # 应用程序
                          router=router,  # 路由器
                          debug=debug)  # 调试模式


get_allocator = lambda *args,**kwargs: \
           orchestrator_repo.get_allocator(*args, **kwargs)  # 获取分配器的快捷方式
get_scheduler = lambda *args,**kwargs: \
           orchestrator_repo.get_scheduler(*args, **kwargs)  # 获取调度器的快捷方式