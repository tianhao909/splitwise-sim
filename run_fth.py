import logging  # 导入日志记录模块
import os  # 导入操作系统接口模块
import random  # 导入随机数生成模块
import sys  # 导入系统特定参数和功能模块

import hydra  # 导入Hydra配置管理库

from hydra.utils import instantiate  # 从Hydra工具中导入实例化函数
from hydra.utils import get_original_cwd, to_absolute_path  # 从Hydra工具中导入获取原始工作目录和转换为绝对路径的函数
from omegaconf import DictConfig, OmegaConf  # 从OmegaConf中导入字典配置和OmegaConf类

from simulator import TraceSimulator  # 从simulator模块中导入TraceSimulator类
from initialize import *  # 从initialize模块中导入所有内容

# 注册自定义的Hydra解析器
OmegaConf.register_new_resolver("eval", eval)  # 注册一个新的解析器"eval"，使用Python的eval函数

def run_simulation(cfg):
   hardware_repo = init_hardware_repo(cfg)  # 初始化硬件仓库
   model_repo = init_model_repo(cfg)  # 初始化模型仓库
   orchestrator_repo = init_orchestrator_repo(cfg)  # 初始化编排器仓库
   performance_model = init_performance_model(cfg)  # 初始化性能模型
   power_model = init_power_model(cfg)  # 初始化功耗模型
   cluster = init_cluster(cfg)  # 初始化集群
   router = init_router(cfg, cluster)  # 初始化路由器
   arbiter = init_arbiter(cfg, cluster)  # 初始化仲裁器
   applications = init_applications(cfg, cluster, router, arbiter)  # 初始化应用程序
   trace = init_trace(cfg)  # 初始化跟踪
   for application in applications.values():
       router.add_application(application)  # 将应用程序添加到路由器
       arbiter.add_application(application)  # 将应用程序添加到仲裁器
   sim = TraceSimulator(trace=trace,  # 创建TraceSimulator实例
                        cluster=cluster,
                        applications=applications,
                        router=router,
                        arbiter=arbiter,
                        end_time=cfg.end_time)
   init_start_state(cfg,  # 初始化开始状态
                    cluster=cluster,
                    applications=applications,
                    router=router,
                    arbiter=arbiter)
   sim.run()  # 运行模拟

@hydra.main(config_path="configs", config_name="config", version_base=None)
def run(cfg: DictConfig) -> None:
   # 打印配置
   #print(OmegaConf.to_yaml(cfg, resolve=False))  # 打印配置（未解析）
   #hydra_cfg = hydra.core.hydra_config.HydraConfig.get()  # 获取Hydra配置
   #print(OmegaConf.to_yaml(hydra_cfg, resolve=False))  # 打印Hydra配置（未解析）

   # 初始化随机数生成器
   random.seed(cfg.seed)  # 设置随机数种子

   # 删除现有的oom.csv文件（如果存在）
   if os.path.exists("oom.csv"):
       os.remove("oom.csv")  # 删除oom.csv文件

   run_simulation(cfg)  # 运行模拟

if __name__ == "__main__":
   run()  # 如果脚本作为主程序运行，则调用run函数