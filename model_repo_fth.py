import logging  # 导入日志库
import utils  # 导入utils模块
from hydra.utils import instantiate  # 从hydra.utils导入instantiate函数
from model import Model, GenerativeLLM  # 从model模块导入Model和GenerativeLLM类

# needed by hydra instantiate  # 用于hydra instantiate
import model  # 导入model模块

model_repo = None  # 初始化model_repo为None

class ModelRepo():  # 定义ModelRepo类
   """
   Repository of model configurations for dynamic instantiation.  # 模型配置的仓库，用于动态实例化
   """
   def __init__(self,  # 定义构造函数
                model_architectures_path,  # 模型架构配置路径
                model_sizes_path):  # 模型大小配置路径
       global model_repo  # 声明使用全局变量model_repo
       model_repo = self  # 将当前实例赋值给全局变量model_repo
       self.model_architecture_configs = self.get_model_architecture_configs(  # 获取模型架构配置
                                       model_architectures_path)  # 调用get_model_architecture_configs方法
       self.model_size_configs = self.get_model_size_configs(model_sizes_path)  # 获取模型大小配置

   def get_model_architecture_configs(self, model_architectures_path):  # 定义获取模型架构配置的方法
       return utils.read_all_yaml_cfgs(model_architectures_path)  # 调用utils.read_all_yaml_cfgs方法读取配置文件

   def get_model_size_configs(self, model_sizes_path):  # 定义获取模型大小配置的方法
       return utils.read_all_yaml_cfgs(model_sizes_path)  # 调用utils.read_all_yaml_cfgs方法读取配置文件

   def get_model_architecture(self, model_architecture_name):  # 定义获取模型架构的方法
       cfg = self.model_architecture_configs[model_architecture_name]  # 根据名称获取配置
       return instantiate(cfg)  # 实例化配置

   def get_model_size(self, model_size_name):  # 定义获取模型大小的方法
       cfg = self.model_size_configs[model_size_name]  # 根据名称获取配置
       return instantiate(cfg)  # 实例化配置

   def get_model(self, model_architecture, model_size, model_parallelism):  # 定义获取模型的方法
       return GenerativeLLM(name=model_architecture.name,  # 创建GenerativeLLM实例
                            architecture=model_architecture,  # 传入模型架构
                            size=model_size,  # 传入模型大小
                            parallelism=model_parallelism)  # 传入并行性

get_model_architecture = lambda *args,**kwargs: \  # 定义获取模型架构的lambda函数
           model_repo.get_model_architecture(*args, **kwargs)  # 调用model_repo的get_model_architecture方法
get_model_size = lambda *args,**kwargs: \  # 定义获取模型大小的lambda函数
                       model_repo.get_model_size(*args, **kwargs)  # 调用model_repo的get_model_size方法
get_model = lambda *args,**kwargs: \  # 定义获取模型的lambda函数
           model_repo.get_model(*args, **kwargs)  # 调用model_repo的get_model方法