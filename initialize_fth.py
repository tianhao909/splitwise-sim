"""
Utility functions for initializing the simulation environment.
"""

import logging
import os

from hydra.utils import instantiate  # 从hydra.utils模块导入instantiate函数
from hydra.utils import get_original_cwd  # 从hydra.utils模块导入get_original_cwd函数

from application import Application  # 从application模块导入Application类
from cluster import Cluster  # 从cluster模块导入Cluster类
from hardware_repo import HardwareRepo  # 从hardware_repo模块导入HardwareRepo类
from model_repo import ModelRepo  # 从model_repo模块导入ModelRepo类
from orchestrator_repo import OrchestratorRepo  # 从orchestrator_repo模块导入OrchestratorRepo类
from start_state import load_start_state  # 从start_state模块导入load_start_state函数
from trace import Trace  # 从trace模块导入Trace类


def init_trace(cfg):
   trace_path = os.path.join(get_original_cwd(), cfg.trace.path)  # 获取trace文件的路径
   trace = Trace.from_csv(trace_path)  # 从CSV文件初始化Trace对象
   return trace  # 返回Trace对象


def init_hardware_repo(cfg):
   processors_path = os.path.join(get_original_cwd(), cfg.hardware_repo.processors)  # 获取处理器配置文件的路径
   interconnects_path = os.path.join(get_original_cwd(), cfg.hardware_repo.interconnects)  # 获取互连配置文件的路径
   skus_path = os.path.join(get_original_cwd(), cfg.hardware_repo.skus)  # 获取SKU配置文件的路径
   hardware_repo = HardwareRepo(processors_path, interconnects_path, skus_path)  # 初始化HardwareRepo对象
   return hardware_repo  # 返回HardwareRepo对象


def init_model_repo(cfg):
   model_architectures_path = os.path.join(get_original_cwd(), cfg.model_repo.architectures)  # 获取模型架构配置文件的路径
   model_sizes_path = os.path.join(get_original_cwd(), cfg.model_repo.sizes)  # 获取模型大小配置文件的路径
   model_repo = ModelRepo(model_architectures_path, model_sizes_path)  # 初始化ModelRepo对象
   return model_repo  # 返回ModelRepo对象


def init_orchestrator_repo(cfg):
   allocators_path = os.path.join(get_original_cwd(), cfg.orchestrator_repo.allocators)  # 获取分配器配置文件的路径
   schedulers_path = os.path.join(get_original_cwd(), cfg.orchestrator_repo.schedulers)  # 获取调度器配置文件的路径
   orchestrator_repo = OrchestratorRepo(allocators_path, schedulers_path)  # 初始化OrchestratorRepo对象
   return orchestrator_repo  # 返回OrchestratorRepo对象


def init_performance_model(cfg):
   performance_model = instantiate(cfg.performance_model)  # 根据配置初始化性能模型
   return performance_model  # 返回性能模型对象


def init_power_model(cfg):
   power_model = instantiate(cfg.power_model)  # 根据配置初始化功耗模型
   return power_model  # 返回功耗模型对象


def init_cluster(cfg):
   cluster = Cluster.from_config(cfg.cluster)  # 根据配置初始化集群
   return cluster  # 返回集群对象


def init_router(cfg, cluster):
   router = instantiate(cfg.router, cluster=cluster)  # 根据配置和集群初始化路由器
   return router  # 返回路由器对象


def init_arbiter(cfg, cluster):
   arbiter = instantiate(cfg.arbiter, cluster=cluster)  # 根据配置和集群初始化仲裁器
   return arbiter  # 返回仲裁器对象


def init_applications(cfg, cluster, router, arbiter):
   applications = {}  # 初始化应用程序字典
   for application_cfg in cfg.applications:  # 遍历每个应用程序配置
       application = Application.from_config(application_cfg, cluster=cluster, router=router, arbiter=arbiter)  # 根据配置初始化应用程序
       applications[application_cfg.application_id] = application  # 将应用程序添加到字典中
   return applications  # 返回应用程序字典


def init_start_state(cfg, **kwargs):
   load_start_state(cfg.start_state, **kwargs)  # 根据配置加载初始状态


if __name__ == "__main__":
   pass  # 如果作为主程序运行，不执行任何操作