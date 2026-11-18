# groungding-vla 的实验可以记录到这里 
https://scndjqptor2s.feishu.cn/wiki/JTqkw2UPXiZikjktGjxcxCkGn0d，使用飞书cli
现在总表里简单总结，然后再后面单独列一项说明实验，一些重复的配置就不用介绍了，就说和之前xx次实验一致，然后每次实验都写个编号吧，比如e001，e002这种

# 仿真环境 和代仿真码
 /share/project/robot-rfm/robot-exp/usr/cjy/envs 
 /share/project/robot-rfm/robot-exp/usr/cjy/simulation

 # 公共数据集
 后续训练使用 LeRobot v3 格式的数据集。
 /share/project/robot-rfm/robot-raw-data
 /share/project/robot-rfm/robot-processed-data

 # smoke 中间产物记得及时清理
 /share/project/robot-rfm/robot-exp/usr/cjy/project/starVLA/playground/Checkpoints 只保留正式训练的

 # 代码记录
 改动或者添加某个功能前用git保存一下，commit一版本，然后改动的时候保留原逻辑分支
