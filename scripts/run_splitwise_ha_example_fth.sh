```bash
SCHEDULER=mixed_pool  # 设置调度器为混合池模式
NUM_A100=1            # 设置A100服务器的数量为1
NUM_H100=1            # 设置H100服务器的数量为1
START_STATE=splitwise # 设置启动状态为splitwise
TRACE=test_trace      # 设置跟踪文件名为test_trace

python run.py \
    applications.0.scheduler=$SCHEDULER \  # 设置应用程序的调度器为之前定义的SCHEDULER变量
    cluster=half_half \                    # 设置集群模式为一半一半
    cluster.servers.0.count=$NUM_A100 \    # 设置集群中第一种服务器的数量为之前定义的NUM_A100变量
    cluster.servers.1.count=$NUM_H100 \    # 设置集群中第二种服务器的数量为之前定义的NUM_H100变量
    start_state=$START_STATE \             # 设置启动状态为之前定义的START_STATE变量
    start_state.split_type=heterogeneous \ # 设置启动状态的拆分类型为异构
    performance_model=db \                 # 设置性能模型为数据库
    trace.filename=$TRACE \                # 设置跟踪文件名
    debug=True \                           # 设置调试模式为真
    seed=0                                 # 设置随机种子为0
```