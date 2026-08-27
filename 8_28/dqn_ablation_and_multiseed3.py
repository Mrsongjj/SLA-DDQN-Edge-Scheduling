import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import time
import heapq
from typing import List, Dict, Tuple, Any
import os
import torch.nn.functional as F

# ============ 中文字体配置 ============
import matplotlib

import os
import json
import pickle

# 创建必要的目录
os.makedirs("experiment_results", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)

def save_experiment_data(filename, data):
    """保存实验数据到 JSON"""
    path = os.path.join("experiment_results", filename)
    # 将 numpy 类型转换为 list 以便 JSON 序列化
    def default(obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return str(obj)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, default=default)
    print(f"💾 实验数据已保存至: {path}")

def load_experiment_data(filename):
    """加载 JSON 实验数据"""
    path = os.path.join("experiment_results", filename)
    if not os.path.exists(path):
        print(f"❌ 数据文件不存在: {path}")
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# ============ 强制使用 CPU (解决 RTX 50 系显卡兼容性问题) ============
import os
# 自动检测，如果电脑有可用的 GPU 就用 GPU，否则回退到 CPU
torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"=======================================")
print(f"使用设备: {torch_device}")
# 如果成功检测到 GPU，打印一下显卡名字确认一下
if torch.cuda.is_available():
    print(f"显卡型号: {torch.cuda.get_device_name(0)}")
print(f"=======================================")
# ============ 新增:从已训练模型配置文件加载参数 ============
import json


def save_config_to_file(config, filepath):
    """保存配置到JSON文件"""
    config_dict = config.to_dict()
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=4, ensure_ascii=False)
    print(f"✅ 配置已保存到 {filepath}")


def load_config_from_file(filepath):
    """从JSON文件加载配置"""
    with open(filepath, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)

    config = ExperimentConfig(**config_dict)
    print(f"✅ 配置已从 {filepath} 加载")
    return config

# ============ 新增: 配置管理类 ============
class ExperimentConfig:
    """实验配置管理类"""

    def __init__(self,
                 # 设备配置
                 num_boards=3,
                 num_servers=1,
                 wireless_ratio=1,
                 sla_deadlines=None,  # 各优先级截止时间(s)
                 use_action_mask=True,  # 是否启用动作掩码
                 use_priority_reward=True,  # ✅ 消融实验新增: 是否启用优先级感知奖励项
                 use_per=True,  # ✅ 消融实验新增: 是否启用优先级经验回放(PER)，False则退化为均匀回放
                 tardiness_penalty=60.0,  # 迟到惩罚系数（按比例）
                 fire_capture_interval=4,
                 energy_ref=3000.0,  # 能耗归一化参考(J)
                 reward_clip=20.0,  # 奖励裁剪阈值
                 arrival_every_step=True,
                 channel_fluctuation='normal',

    # 训练参数
                 episodes=2000,
                 max_steps=1000,
                 time_step=5.0,

                 # 任务生成参数
                 initial_task_count=5,
                 task_arrival_rate=(0, 1),  # 每步到达任务数范围
                 task_allocation_interval=1,  # ✅ 新增:任务分配间隔(每N个时间步分配一个任务)

                 # 奖励函数权重
                 alpha_delay=1.0,
                 alpha_energy=0.5,
                 base_reward_factor=20,
                 base_reward_const=50,
                 load_penalty_factor=5,

                 # 其他
                 render_interval=100,
                 save_path='ddqn_model'):
        # 设备配置
        self.num_boards = num_boards
        self.num_servers = num_servers
        self.wireless_ratio = wireless_ratio

        # 训练参数
        self.episodes = episodes
        self.max_steps = max_steps
        self.time_step = time_step

        # 任务生成参数
        self.initial_task_count = initial_task_count
        self.task_arrival_rate = task_arrival_rate
        self.task_allocation_interval = task_allocation_interval  # ✅ 新增

        # 奖励函数权重
        self.alpha_delay = alpha_delay
        self.alpha_energy = alpha_energy
        self.base_reward_factor = base_reward_factor
        self.base_reward_const = base_reward_const
        self.load_penalty_factor = load_penalty_factor

        # 其他
        self.fire_capture_interval = fire_capture_interval  # ✅ 记录间隔
        self.render_interval = render_interval
        self.save_path = save_path
        self.sla_deadlines = sla_deadlines or {1: 360, 2: 300, 3: 240, 4: 180, 5: 120}
        self.use_action_mask = use_action_mask
        self.use_priority_reward = use_priority_reward  # ✅ 消融实验新增
        self.use_per = use_per  # ✅ 消融实验新增
        self.tardiness_penalty = tardiness_penalty
        self.energy_ref = energy_ref
        self.reward_clip = reward_clip
        self.arrival_every_step = arrival_every_step
        self.channel_fluctuation = channel_fluctuation

    def print_config(self):
        """打印配置信息"""
        print("=" * 80)
        print("实验配置:")
        print("=" * 80)
        print(f"\n📦 设备配置:")
        print(f"  服务器数量: {self.num_servers}")
        print(f"  开发板数量: {self.num_boards}")
        print(f"  无线连接比例: {self.wireless_ratio * 100:.0f}%")
        print(f"  总设备数: {self.num_servers + self.num_boards}")

        print(f"\n⚙️ 训练参数:")
        print(f"  训练轮数: {self.episodes}")
        print(f"  每轮最大步数: {self.max_steps}")
        print(f"  时间步长: {self.time_step}秒")

        print(f"\n📋 任务生成:")
        print(f"  初始任务数: {self.initial_task_count}")
        print(f"  任务到达率: {self.task_arrival_rate[0]}-{self.task_arrival_rate[1]} 任务/步")
        print(f"  任务分配间隔: 每{self.task_allocation_interval}个时间步分配一个任务")  # ✅ 新增

        print(f"\n🎯 奖励函数权重:")
        print(f"  时延权重 (α_delay): {self.alpha_delay}")
        print(f"  功耗权重 (α_energy): {self.alpha_energy}")
        print(f"  基础奖励系数: priority × {self.base_reward_factor} + {self.base_reward_const}")
        print(f"  负载惩罚系数: {self.load_penalty_factor}")

        print(f"\n💾 其他:")
        print(f"  渲染间隔: {self.render_interval} 轮")
        print(f"  模型保存路径: {self.save_path}")
        print("=" * 80 + "\n")

    def to_dict(self):
        """转换为字典"""
        return {
            'num_boards': self.num_boards,
            'num_servers': self.num_servers,
            'wireless_ratio': self.wireless_ratio,
            'episodes': self.episodes,
            'max_steps': self.max_steps,
            'time_step': self.time_step,
            'initial_task_count': self.initial_task_count,
            'task_arrival_rate': self.task_arrival_rate,
            'task_allocation_interval': self.task_allocation_interval,  # ✅ 新增
            'alpha_delay': self.alpha_delay,
            'alpha_energy': self.alpha_energy,
            'base_reward_factor': self.base_reward_factor,
            'base_reward_const': self.base_reward_const,
            'load_penalty_factor': self.load_penalty_factor,
            'render_interval': self.render_interval,
            'save_path': self.save_path
        }

# ============ 新增: 信道模型类 ============
class ChannelModel:
    """
    信道模型: 支持有线和无线信道
    - 有线信道: 稳定带宽
    - 无线信道: 使用马尔可夫链建模时变信道 (新增：支持设置波动频率)
    """

    def __init__(self, is_wireless=False, fluctuation_mode='normal'):
        """
        初始化信道模型

        参数:
        is_wireless: 是否为无线信道
        fluctuation_mode: 波动模式 ('slow', 'normal', 'fast')
        """
        self.is_wireless = is_wireless
        self.fluctuation_mode = fluctuation_mode

        if is_wireless:
            # 无线信道: 3状态马尔可夫链 (好/中/差)
            self.states = ['good', 'medium', 'bad']
            self.current_state = 'good'

            # 状态转移概率矩阵 [from_state][to_state]
            if fluctuation_mode == 'slow':
                # 极慢衰落/准静态：大概率保持当前状态
                self.transition_matrix = {
                    'good': {'good': 0.95, 'medium': 0.04, 'bad': 0.01},
                    'medium': {'good': 0.05, 'medium': 0.90, 'bad': 0.05},
                    'bad': {'good': 0.01, 'medium': 0.04, 'bad': 0.95}
                }
            elif fluctuation_mode == 'fast':
                # 快衰落/高频抖动：状态剧烈变化，极易转移
                self.transition_matrix = {
                    'good': {'good': 0.30, 'medium': 0.40, 'bad': 0.30},
                    'medium': {'good': 0.35, 'medium': 0.30, 'bad': 0.35},
                    'bad': {'good': 0.30, 'medium': 0.40, 'bad': 0.30}
                }
            else:
                # normal (默认中等波动)
                self.transition_matrix = {
                    'good': {'good': 0.7, 'medium': 0.25, 'bad': 0.05},
                    'medium': {'good': 0.3, 'medium': 0.5, 'bad': 0.2},
                    'bad': {'good': 0.1, 'medium': 0.3, 'bad': 0.6}
                }

            # 不同状态下的信道质量参数
            self.channel_params = {
                'good': {'bandwidth': 500.0, 'snr': 25.0, 'loss_rate': 0.01},  # Mbps
                'medium': {'bandwidth': 200.0, 'snr': 15.0, 'loss_rate': 0.05},
                'bad': {'bandwidth': 50.0, 'snr': 8.0, 'loss_rate': 0.15}
            }
        else:
            # 有线信道: 固定参数
            self.current_state = 'wired'
            self.channel_params = {
                'wired': {'bandwidth': 1000.0, 'snr': 40.0, 'loss_rate': 0.001}  # 千兆网络
            }

    def update_channel_state(self):
        """更新无线信道状态(马尔可夫链状态转移)"""
        if not self.is_wireless:
            return  # 有线信道不变化

        # 根据转移概率矩阵进行状态转移
        probs = self.transition_matrix[self.current_state]
        next_state = np.random.choice(
            list(probs.keys()),
            p=list(probs.values())
        )
        self.current_state = next_state

    def get_bandwidth(self):
        """获取当前带宽(Mbps)"""
        return self.channel_params[self.current_state]['bandwidth']

    def get_snr(self):
        """获取当前信噪比(dB)"""
        return self.channel_params[self.current_state]['snr']

    def get_loss_rate(self):
        """获取当前丢包率"""
        return self.channel_params[self.current_state]['loss_rate']

    def get_state_encoding(self):
        """获取状态编码(用于神经网络输入)"""
        if not self.is_wireless:
            return [1.0, 0.0, 0.0, 0.0]  # [is_wired, good, medium, bad]
        else:
            encoding = [0.0, 0.0, 0.0, 0.0]
            if self.current_state == 'good':
                encoding[1] = 1.0
            elif self.current_state == 'medium':
                encoding[2] = 1.0
            else:  # bad
                encoding[3] = 1.0
            return encoding

    def __repr__(self):
        if self.is_wireless:
            return f"无线({self.current_state}, {self.get_bandwidth():.1f}Mbps)"
        else:
            return f"有线({self.get_bandwidth():.1f}Mbps)"


# ============ 新增: 功率模型类 ============
class PowerModel:
    """
    功率消耗模型
    - 传输功率: 与传输时间和信道质量相关
    - 计算功率: 与计算时间和设备类型相关
    """

    @staticmethod
    def calculate_transmission_power(data_size_mb, channel_model):
        """
        计算传输功率消耗(焦耳 J)

        参数:
        data_size_mb: 数据大小(MB)
        channel_model: 信道模型

        返回:
        power_j: 功率消耗(焦耳)
        """
        # 基础传输功率: 根据信道类型
        if channel_model.is_wireless:
            # 无线传输功率: 2-5W (根据信道质量)
            base_power_w = {
                'good': 2.0,
                'medium': 3.5,
                'bad': 5.0
            }[channel_model.current_state]
        else:
            # 有线传输功率: 0.5W (稳定且低)
            base_power_w = 0.5

        # 传输时间(秒)
        bandwidth_mbps = channel_model.get_bandwidth()
        transmission_time_s = (data_size_mb * 8) / bandwidth_mbps  # 转换为Mbit

        # 考虑丢包重传
        loss_rate = channel_model.get_loss_rate()
        actual_time_s = transmission_time_s * (1 + loss_rate * 2)  # 简化模型

        # 功率 = 功率 × 时间
        power_j = base_power_w * actual_time_s

        return power_j

    @staticmethod
    def calculate_computation_power(execution_time_s, device_type):
        """
        计算计算功率消耗(焦耳 J)

        参数:
        execution_time_s: 执行时间(秒)
        device_type: 设备类型 ('server' or 'board')

        返回:
        power_j: 功率消耗(焦耳)
        """
        # 计算功率(瓦特)
        if device_type == 'server':
            compute_power_w = 150.0  # 服务器: 150W
        else:  # board
            compute_power_w = 15.0  # 开发板: 15W

        power_j = compute_power_w * execution_time_s

        return power_j


def estimate_execution_time(model_type, data_size, urgency=3, device="开发板1"):
    """预估AI模型执行时间和传输时间(保持原有逻辑)"""
    if model_type == 1:
        complexity_factor = 1.0
        base_processing_time = 15
    elif model_type == 2:
        complexity_factor = 2.2
        base_processing_time = 30
    elif model_type == 3:
        complexity_factor = 1.8
        base_processing_time = 25
    else:
        raise ValueError("不支持的模型类型")

    if "服务器" in device:
        device_factor = 0.2
    elif "开发板" in device:
        device_factor = 1.0
    else:
        device_factor = 1.0

    urgency_factor = 1.0 - (urgency - 1) * 0.02

    if model_type == 1:
        data_factor = 3.5
    elif model_type == 2:
        data_factor = 6.0
    elif model_type == 3:
        data_factor = 5.0

    if data_size < 2.0:
        size_adjustment = 0.9
    elif data_size > 10.0:
        size_adjustment = 1.15
    else:
        size_adjustment = 1.0

    execution_time = (
                             base_processing_time + data_factor * data_size
                     ) * complexity_factor * device_factor * urgency_factor * size_adjustment

    min_execution_time = 2.5 if "服务器" in device else 12.0
    execution_time = max(min_execution_time, round(execution_time, 1))

    # 传输时间将由信道模型计算,这里返回0
    transmission_time = 0.0

    return execution_time, transmission_time


# ============ 任务定义(保持不变) ============
class Task:
    id_counter = 0

    def __init__(self, model_type, data_size, priority):
        Task.id_counter += 1
        self.task_id = Task.id_counter
        self.model_type = model_type
        self.data_size = data_size
        self.priority = priority
        self.arrival_time = None
        self.start_time = None
        self.completion_time = None
        self.assigned_device = None

    def __lt__(self, other):
        if self.priority == other.priority:
            return self.arrival_time < other.arrival_time
        return self.priority > other.priority

    def get_execution_time(self, device):
        execution_time, _ = estimate_execution_time(
            self.model_type, self.data_size, self.priority, device
        )
        return execution_time

    def __repr__(self):
        model_names = {1: "火焰", 2: "行人重识别", 3: "人脸识别"}
        model_name = model_names.get(self.model_type, f"未知({self.model_type})")
        return f"任务{self.task_id}(类型:{model_name}, 大小:{self.data_size}MB, 优先级:{self.priority})"


# ============ 设备类(增强版:包含信道模型) ============
class Device:
    def __init__(self, name, channel_model):
        """
        初始化设备

        参数:
        name: 设备名称
        channel_model: 信道模型
        """
        self.name = name
        self.task_queue = []
        self.current_task = None
        self.remaining_time = 0
        self.completed_tasks = []
        self.total_processing_time = 0
        self.total_tasks_processed = 0
        self.is_server = "服务器" in name

        # ✅ 新增: 信道模型
        self.channel = channel_model

        # ✅ 新增: 功耗统计
        self.total_energy_consumed = 0.0  # 焦耳(J)

    def add_task(self, task):
        heapq.heappush(self.task_queue, task)

    def update(self, time_delta):
        """更新设备状态"""
        completed_task = None

        if self.current_task is not None:
            self.remaining_time -= time_delta

            if self.remaining_time <= 0:
                completed_task = self.current_task
                execution_time = self.current_task.get_execution_time(self.name)
                completed_task.completion_time = completed_task.start_time + execution_time
                self.completed_tasks.append(completed_task)

                self.total_processing_time += execution_time
                self.total_tasks_processed += 1

                self.current_task = None
                self.remaining_time = 0

        if self.current_task is None and self.task_queue:
            self.current_task = heapq.heappop(self.task_queue)
            self.current_task.start_time = self.current_task.arrival_time + \
                                           self.estimate_wait_time(self.current_task)

            execution_time = self.current_task.get_execution_time(self.name)
            self.remaining_time = execution_time

        # ✅ 更新信道状态
        self.channel.update_channel_state()

        return completed_task

    def get_task_count_by_priority(self):
        priority_counts = {i: 0 for i in range(1, 6)}
        for task in self.task_queue:
            if 1 <= task.priority <= 5:
                priority_counts[task.priority] += 1
        return priority_counts

    def estimate_wait_time_for_new_task(self, new_task):
        """高效计算新任务的预估等待时间"""
        wait_time = 0

        if self.current_task is not None:
            wait_time += self.remaining_time

        for task in self.task_queue:
            if task.priority > new_task.priority:
                wait_time += task.get_execution_time(self.name)
            elif task.priority == new_task.priority:
                if task.arrival_time < new_task.arrival_time:
                    wait_time += task.get_execution_time(self.name)

        return wait_time

    def estimate_wait_time(self, new_task):
        wait_time = 0

        if self.current_task is not None:
            if self.current_task.priority >= new_task.priority:
                wait_time += self.remaining_time

        for task in sorted(self.task_queue):
            if task.priority >= new_task.priority:
                wait_time += task.get_execution_time(self.name)

        return wait_time

    def calculate_transmission_time(self, data_size_mb):
        """
        根据信道模型计算传输时间

        参数:
        data_size_mb: 数据大小(MB)

        返回:
        transmission_time_s: 传输时间(秒)
        """
        bandwidth_mbps = self.channel.get_bandwidth()
        loss_rate = self.channel.get_loss_rate()

        # 基础传输时间
        base_time_s = (data_size_mb * 8) / bandwidth_mbps

        # 考虑丢包重传
        actual_time_s = base_time_s * (1 + loss_rate * 2)

        return actual_time_s

    def __repr__(self):
        return f"{self.name} [任务数:{len(self.task_queue)}, 信道:{self.channel}]"


class TaskGenerator:
    """基于 Alibaba GPU Cluster Trace 2026 的真实任务生成器"""

    def __init__(self, trace_file="alibaba_gpu_trace.csv"):
        print(f"📦 正在加载 Alibaba Cluster Trace: {trace_file}...")
        try:
            # 读取数据集
            df = pd.read_csv(trace_file)

            # 【优化1】：为了极速读取，将 DataFrame 转换为 list of dicts
            # 强化学习高频 step 中读取 dict 比 pd.iloc 快数十倍
            self.trace_data = df.to_dict('records')
            self.total_tasks = len(self.trace_data)
            self.current_idx = 0
            print(f"✅ 成功加载 {self.total_tasks} 条真实任务轨迹！")
        except Exception as e:
            print(f"❌ 读取数据集失败，请确保CSV文件与脚本在同级目录: {e}")
            self.trace_data = None

    def generate_task(self):
        """从 Alibaba Trace 中提取真实特征并映射为边缘监控任务"""
        # ============ 安全兜底：如果没有找到CSV文件，使用纯随机生成 ============
        if self.trace_data is None:
            model_type = random.choice([1, 2, 3])
            data_size = random.uniform(1.0, 15.0)
            priority = random.randint(1, 5)
            return Task(model_type, round(data_size, 2), priority)

        # ============ 正常逻辑：循环读取真实数据 ============
        if self.current_idx >= self.total_tasks:
            self.current_idx = 0  # 数据读完，从头再来

        # O(1) 极速读取当前行
        row = self.trace_data[self.current_idx]
        self.current_idx += 1

        # 1. 映射任务类型
        model_type = int(row['task_type'])
        if model_type not in [1, 2, 3]:
            model_type = random.choice([1, 2, 3])

        # 2. 映射数据大小 (限制在 1~15 MB 之间)
        raw_mem = float(row['mem_request'])
        mapped_size = 1.0 + (np.log1p(raw_mem) / 7.6) * 14.0
        data_size = max(1.0, min(15.0, mapped_size))

        # 3. 映射优先级
        priority = int(row['priority'])
        if priority not in [1, 2, 3, 4, 5]:
            priority = random.randint(1, 5)

        return Task(model_type, round(data_size, 2), priority)

    def generate_batch(self, count):
        return [self.generate_task() for _ in range(count)]

# ============ 环境类(增强版:包含信道和功耗) ============
class TaskSchedulingEnv:
    def __init__(self, config=None, **kwargs):
        """
        初始化环境

        参数:
        config: ExperimentConfig对象 (优先级最高)
        **kwargs: 单独的配置参数 (如果没有提供config)
        """
        if config is not None:
            self.num_boards = config.num_boards
            self.num_servers = config.num_servers
            self.time_step = config.time_step
            wireless_ratio = config.wireless_ratio
            self.alpha_delay = config.alpha_delay
            self.alpha_energy = config.alpha_energy
            self.base_reward_factor = config.base_reward_factor
            self.base_reward_const = config.base_reward_const
            self.load_penalty_factor = config.load_penalty_factor
            self.initial_task_count = config.initial_task_count
            self.task_arrival_rate = config.task_arrival_rate
            self.max_steps = config.max_steps
            self.task_allocation_interval = config.task_allocation_interval

            # SLA 相关
            self.sla_deadlines = getattr(config, 'sla_deadlines', {1: 360, 2: 300, 3: 240, 4: 180, 5: 120})
            self.use_action_mask = getattr(config, 'use_action_mask', True)
            self.use_priority_reward = getattr(config, 'use_priority_reward', True)  # ✅ 消融实验新增
            self.use_per = getattr(config, 'use_per', True)  # ✅ 消融实验新增
            self.tardiness_penalty = getattr(config, 'tardiness_penalty', 60.0)
            self.energy_ref = getattr(config, 'energy_ref', 3000.0)
            self.reward_clip = getattr(config, 'reward_clip', 200.0)
            self.arrival_every_step = getattr(config, 'arrival_every_step', True)
        else:
            # 使用kwargs或默认值
            self.num_boards = kwargs.get('num_boards', 3)
            self.num_servers = kwargs.get('num_servers', 1)
            self.time_step = kwargs.get('time_step', 1.0)
            wireless_ratio = kwargs.get('wireless_ratio', 0.5)
            self.alpha_delay = kwargs.get('alpha_delay', 1.0)
            self.alpha_energy = kwargs.get('alpha_energy', 0.5)
            self.base_reward_factor = kwargs.get('base_reward_factor', 20)
            self.base_reward_const = kwargs.get('base_reward_const', 50)
            self.load_penalty_factor = kwargs.get('load_penalty_factor', 5)
            self.initial_task_count = kwargs.get('initial_task_count', 5)
            self.task_arrival_rate = kwargs.get('task_arrival_rate', (0, 2))
            self.max_steps = kwargs.get('max_steps', 1000)
            self.task_allocation_interval = kwargs.get('task_allocation_interval', 1)  # ✅ 新增

        self.devices = []

        # 创建服务器(全部有线连接)
        for i in range(self.num_servers):
            channel = ChannelModel(is_wireless=False)
            device_name = f"服务器{i + 1}" if self.num_servers > 1 else "服务器"
            self.devices.append(Device(device_name, channel))

        # 创建开发板(按比例分配有线/无线)
        num_wireless = int(self.num_boards * wireless_ratio)
        for i in range(self.num_boards):
            is_wireless = i < num_wireless
            # 获取配置中的波动模式，传给信道模型
            fluctuation = getattr(config, 'channel_fluctuation', 'normal') if config else 'normal'
            channel = ChannelModel(is_wireless=is_wireless, fluctuation_mode=fluctuation)
            device_name = f"开发板{i + 1}"
            self.devices.append(Device(device_name, channel))

        self.current_time = 0
        self.current_step = 0
        self.task_generator = TaskGenerator()
        self.pending_tasks = []
        self.completed_tasks = []
        self.total_wait_time = 0
        self.total_tasks = 0
        self.current_task = None

        self.state_dim = len(self.devices) * 11 + 3
        self.action_dim = len(self.devices)
        # 约束/整形相关（向后兼容）
        self.sla_deadlines = getattr(config, 'sla_deadlines', {1:360,2:300,3:240,4:180,5:120}) if config is not None else {1:360,2:300,3:240,4:180,5:120}
        self.use_action_mask = getattr(config, 'use_action_mask', True) if config is not None else True
        self.use_priority_reward = getattr(config, 'use_priority_reward', True) if config is not None else True  # ✅ 消融实验新增
        self.use_per = getattr(config, 'use_per', True) if config is not None else True  # ✅ 消融实验新增
        self.tardiness_penalty = getattr(config, 'tardiness_penalty', 60.0) if config is not None else 60.0
        self.energy_ref = getattr(config, 'energy_ref', 3000.0) if config is not None else 3000.0
        self.reward_clip = getattr(config, 'reward_clip', 200.0) if config is not None else 200.0
        self.arrival_every_step = getattr(config, 'arrival_every_step', True) if config is not None else True


        print(f"✅ 环境初始化完成:")
        print(f"   设备配置: {self.num_servers}个服务器 + {self.num_boards}个开发板")
        print(f"   无线开发板: {num_wireless}个 ({wireless_ratio * 100:.0f}%)")
        print(f"   状态维度: {self.state_dim}")
        print(f"   动作维度: {self.action_dim}")
        print(f"   奖励权重: 时延={self.alpha_delay}, 功耗={self.alpha_energy}")
        print(f"   任务分配间隔: 每{self.task_allocation_interval}个时间步")  # ✅ 新增

    def _calculate_deadline(self, task):
        """
        根据任务优先级和数据量动态计算截止时间
        公式：Deadline = Base[prio] * (0.5 + 0.5 * size / 10.0)
        含义：以 10MB 为基准，数据量越小时间越短，数据量越大时间越宽裕
        """
        base_deadline = self.sla_deadlines.get(task.priority, 360.0)

        # 缩放因子：
        # 1MB -> 0.55x (更紧迫)
        # 10MB -> 1.0x (基准)
        # 30MB -> 2.0x (更宽裕)
        scaling_factor = 0.5 + 0.5 * (task.data_size / 10.0)

        return base_deadline * scaling_factor

    def step(self, action):
        should_allocate_task = (self.current_step % self.task_allocation_interval == 0)

        # ============ ✅ 修改核心：混合流量生成逻辑 (支持浮点速率) ============

        # ============ ✅ 修改核心：Alibaba 真实特征 + 泊松分布到达 (Poisson Process) ============
        if self.arrival_every_step:
            # 根据设定的 task_arrival_rate 计算泊松分布的 λ (期望到达率)
            lam = sum(self.task_arrival_rate) / 2.0
            # 真实边缘环境中，任务到达服从泊松分布，产生高度的突发性 (Bursty traffic)
            arrival_count = np.random.poisson(lam)

            for _ in range(arrival_count):
                t = self.task_generator.generate_task()
                t.arrival_time = self.current_time
                self.pending_tasks.append(t)
        else:
            if not self.pending_tasks:
                lam = sum(self.task_arrival_rate) / 2.0
                arrival_count = max(1, np.random.poisson(lam))  # 至少保证有1个任务
                for _ in range(arrival_count):
                    t = self.task_generator.generate_task()
                    t.arrival_time = self.current_time
                    self.pending_tasks.append(t)

        reward = 0
        info = {}

        if should_allocate_task and self.pending_tasks:
            task = self.pending_tasks.pop(0)
            device_idx = action

            if device_idx < len(self.devices):
                device = self.devices[device_idx]
                task.assigned_device = device.name

                wait_time = device.estimate_wait_time(task)
                execution_time = task.get_execution_time(device.name)
                transmission_time = device.calculate_transmission_time(task.data_size)
                total_time = wait_time + transmission_time + execution_time

                transmission_energy = PowerModel.calculate_transmission_power(task.data_size, device.channel)
                computation_energy = PowerModel.calculate_computation_power(execution_time,
                                                                            'server' if device.is_server else 'board')
                total_energy = transmission_energy + computation_energy
                device.total_energy_consumed += total_energy

                # 使用动态计算的 Deadline
                deadline = self._calculate_deadline(task)

                delay_norm = (total_time / max(1.0, deadline))
                energy_norm = (total_energy / max(1.0, self.energy_ref))
                queue_length = len(device.task_queue) + (1 if device.current_task is not None else 0)
                load_norm = queue_length / 10.0

                # ✅ 消融实验: use_priority_reward=False 时，用固定的平均优先级(3)替代
                # task.priority，从而保留奖励量级不变，但去掉"优先级感知"这一项的区分度
                _priority_term = task.priority if getattr(self, 'use_priority_reward', True) else 3
                base_reward = _priority_term * self.base_reward_factor + self.base_reward_const
                delay_penalty = self.alpha_delay * 50.0 * delay_norm
                energy_penalty = self.alpha_energy * 50.0 * energy_norm
                load_penalty = self.load_penalty_factor * load_norm
                tardiness = max(0.0, delay_norm - 1.0)
                tardiness_penalty = self.tardiness_penalty * tardiness

                reward = base_reward - delay_penalty - energy_penalty - load_penalty - tardiness_penalty

                device.add_task(task)
                self.total_tasks += 1

                info = {
                    "task": task,
                    "device": device.name,
                    "wait_time": wait_time,
                    "total_time": total_time,
                    "total_energy": total_energy,
                    "channel_state": device.channel.current_state if device.channel.is_wireless else "wired",
                    "allocated": True,
                    "deadline": deadline,
                    "delay_norm": delay_norm
                }
        else:
            info = {"allocated": False}
            reward = 0

        # 设备更新
        for device in self.devices:
            completed_task = device.update(self.time_step)
            if completed_task:
                self.completed_tasks.append(completed_task)
                wait_time = completed_task.start_time - completed_task.arrival_time
                self.total_wait_time += wait_time

        self.current_time += self.time_step
        self.current_step += 1

        if self.pending_tasks:
            self.current_task = self.pending_tasks[0]
        else:
            self.current_task = None

        done = self.current_step >= self.max_steps
        next_state = self._get_state()

        return next_state, reward, done, info

    def reset(self):
        """重置环境"""
        for device in self.devices:
            device.task_queue = []
            device.current_task = None
            device.remaining_time = 0
            device.completed_tasks = []
            device.total_processing_time = 0
            device.total_tasks_processed = 0
            device.total_energy_consumed = 0.0

            if device.channel.is_wireless:
                device.channel.current_state = 'good'

        self.current_time = 0
        self.current_step = 0
        self.pending_tasks = []
        self.completed_tasks = []
        self.total_wait_time = 0
        self.total_tasks = 0

        # ✅ 使用配置的初始任务数
        initial_tasks = self.task_generator.generate_batch(self.initial_task_count)
        for task in initial_tasks:
            task.arrival_time = self.current_time
            self.pending_tasks.append(task)

        if self.pending_tasks:
            self.current_task = self.pending_tasks[0]
        else:
            self.current_task = None

        return self._get_state()

    def _get_state(self):
        """
        获取当前状态
        维度: len(devices) * 11 + 3 (修改后)
        """
        state = []

        for device in self.devices:
            # 1. 队列长度 (1维)
            queue_length = len(device.task_queue)
            state.append(queue_length / 20.0)

            # 2. 各优先级任务数量 (5维)
            priority_counts = device.get_task_count_by_priority()
            for priority in range(1, 6):
                state.append(min(priority_counts[priority], 10) / 10.0)

            # 3. 预估等待时间 (1维)
            if self.current_task:
                estimated_wait = device.estimate_wait_time_for_new_task(self.current_task)
                state.append(min(estimated_wait, 300.0) / 300.0)
            else:
                state.append(0.0)

            # 4. 信道状态 (4维)
            channel_encoding = device.channel.get_state_encoding()
            state.extend(channel_encoding)

        # ✅ 修改核心：任务信息从 2维 增加到 3维
        if self.current_task:
            # 1. 任务类型 (1-3)
            state.append(self.current_task.model_type / 3.0)
            # 2. 数据大小 (1-30MB)
            state.append(min(self.current_task.data_size, 15.0) / 15.0)
            # 3. 优先级 (1-5) -> 归一化
            state.append(self.current_task.priority / 5.0)
        else:
            state.extend([0.0, 0.0, 0.0])  # 空任务补 0

        return torch.FloatTensor(state).to(torch_device)

    def render(self):
        """渲染环境状态"""
        print(f"\n=== 时间: {self.current_time:.1f}秒 ===")
        print(f"待分配任务: {len(self.pending_tasks)}")
        print(f"已完成任务: {len(self.completed_tasks)}")

        if self.total_tasks > 0:
            avg_wait_time = self.total_wait_time / self.total_tasks
            total_energy = sum(d.total_energy_consumed for d in self.devices)
            print(f"平均等待时间: {avg_wait_time:.2f}秒")
            print(f"总功耗: {total_energy:.2f}焦耳")

        for device in self.devices:
            print(f"{device.name}: 队列 {len(device.task_queue)}任务, "
                  f"信道:{device.channel}, 功耗:{device.total_energy_consumed:.1f}J")
            if device.current_task:
                print(f"  当前执行: {device.current_task}, 剩余: {device.remaining_time:.1f}秒")
    def _estimate_total_time_for(self, task, device):
        wait_time = device.estimate_wait_time(task)
        exec_time = task.get_execution_time(device.name)
        trans_time = device.calculate_transmission_time(task.data_size)
        return wait_time + trans_time + exec_time

    # === 新增：基于 SLA 的动作掩码（True=可选；保证至少有一个可选）===
    def get_action_mask(self):
        mask = torch.ones(self.action_dim, dtype=torch.bool, device=torch_device)
        if not getattr(self, 'use_action_mask', True):
            return mask
        if self.current_task is None:
            return mask

        # ✅ 修改：使用动态 Deadline 进行掩码计算
        deadline = self._calculate_deadline(self.current_task)

        totals = []
        for i, dev in enumerate(self.devices):
            tt = self._estimate_total_time_for(self.current_task, dev)
            totals.append(tt)
            if tt > deadline:
                mask[i] = False

        if not mask.any():
            best_idx = int(np.argmin(totals)) if len(totals) > 0 else 0
            mask[best_idx] = True

        return mask


# ==== 替换：优先经验回放（修复实现 & 支持 action_mask）====
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.Experience = namedtuple("Experience",
                                     field_names=[
                                         "state", "action", "reward", "next_state",
                                         "done", "action_mask", "next_action_mask"
                                     ])

    def add(self, state, action, reward, next_state, done,
            action_mask=None, next_action_mask=None):
        """
        action_mask/next_action_mask: torch.bool, shape [action_dim]
        """
        exp = self.Experience(state, action, reward, next_state, done,
                              action_mask, next_action_mask)

        if len(self.buffer) < self.capacity:
            self.buffer.append(exp)
        else:
            self.buffer[self.position] = exp

        # 用当前最大优先级初始化新样本优先级（至少为1.0）
        max_pri = self.priorities.max() if self.buffer else 1.0
        self.priorities[self.position] = max(1.0, float(max_pri))

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) < batch_size:
            return (None,) * 8  # 对齐返回数量

        valid_pri = self.priorities[:len(self.buffer)]
        probs = valid_pri ** self.alpha
        if np.sum(probs) <= 0 or np.isnan(probs).any():
            probs = np.ones_like(valid_pri) / len(valid_pri)
        else:
            probs = probs / np.sum(probs)

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max() if weights.max() > 0 else 1.0

        exps = [self.buffer[i] for i in indices]
        states = torch.stack([e.state for e in exps])
        actions = torch.tensor([e.action for e in exps], dtype=torch.long, device=torch_device)
        rewards = torch.tensor([e.reward for e in exps], dtype=torch.float, device=torch_device)
        next_states = torch.stack([e.next_state for e in exps])
        dones = torch.tensor([e.done for e in exps], dtype=torch.float, device=torch_device)
        weights = torch.tensor(weights, dtype=torch.float, device=torch_device)

        # 将掩码堆叠为 [B, A] 的 bool 张量；老数据可能没有掩码，回退为全 True
        def _stack_masks(ms, action_dim):
            out = []
            for m in ms:
                if isinstance(m, torch.Tensor):
                    out.append(m.to(torch_device))
                else:
                    # 若无掩码，默认全可用
                    out.append(torch.ones(action_dim, dtype=torch.bool, device=torch_device))
            return torch.stack(out, dim=0)

        action_dim = states.shape[-1]  # 无法直接得到动作维，这里不可靠；改由调用方传
        # 因无法从状态维度可靠推断动作维，这里改为从一个样本的掩码推断：
        sample_mask = exps[0].action_mask
        if isinstance(sample_mask, torch.Tensor):
            action_dim = sample_mask.numel()
        else:
            # 调用方保证首次写入时为 tensor；若不是，退回 1（不影响后续）
            action_dim = 1

        cur_masks = _stack_masks([e.action_mask for e in exps], action_dim)
        next_masks = _stack_masks([e.next_action_mask for e in exps], action_dim)

        return states, actions, rewards, next_states, dones, indices, weights, (cur_masks, next_masks)

    def update_priorities(self, indices, prios):
        self.priorities[indices] = np.asarray(prios, dtype=np.float32)

    def __len__(self):
        return len(self.buffer)




class UniformReplayBuffer:
    """✅ 消融实验新增: 均匀采样回放缓冲区，接口与 PrioritizedReplayBuffer 完全对齐，
    用于 use_per=False 时替换 PER，从而单独剥离"优先级经验回放"这一项的贡献。
    sample() 返回的 weights 恒为 1（即不做重要性采样加权），
    update_priorities() 为空操作（均匀回放不维护优先级）。
    """
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.Experience = namedtuple("Experience",
                                     field_names=[
                                         "state", "action", "reward", "next_state",
                                         "done", "action_mask", "next_action_mask"
                                     ])

    def add(self, state, action, reward, next_state, done,
            action_mask=None, next_action_mask=None):
        exp = self.Experience(state, action, reward, next_state, done,
                              action_mask, next_action_mask)
        if len(self.buffer) < self.capacity:
            self.buffer.append(exp)
        else:
            self.buffer[self.position] = exp
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) < batch_size:
            return (None,) * 8

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        exps = [self.buffer[i] for i in indices]
        states = torch.stack([e.state for e in exps])
        actions = torch.tensor([e.action for e in exps], dtype=torch.long, device=torch_device)
        rewards = torch.tensor([e.reward for e in exps], dtype=torch.float, device=torch_device)
        next_states = torch.stack([e.next_state for e in exps])
        dones = torch.tensor([e.done for e in exps], dtype=torch.float, device=torch_device)
        # 均匀采样，不做重要性采样修正，权重恒为 1
        weights = torch.ones(batch_size, dtype=torch.float, device=torch_device)

        def _stack_masks(ms, action_dim):
            out = []
            for m in ms:
                if isinstance(m, torch.Tensor):
                    out.append(m.to(torch_device))
                else:
                    out.append(torch.ones(action_dim, dtype=torch.bool, device=torch_device))
            return torch.stack(out, dim=0)

        sample_mask = exps[0].action_mask
        action_dim = sample_mask.numel() if isinstance(sample_mask, torch.Tensor) else 1

        cur_masks = _stack_masks([e.action_mask for e in exps], action_dim)
        next_masks = _stack_masks([e.next_action_mask for e in exps], action_dim)

        return states, actions, rewards, next_states, dones, indices, weights, (cur_masks, next_masks)

    def update_priorities(self, indices, prios):
        pass  # 均匀回放不维护优先级，空操作

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, dueling=True):
        super().__init__()
        self.dueling = dueling
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        if dueling:
            self.value = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1)
            )
            self.adv = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, action_dim)
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, action_dim)
            )

    def forward(self, x):
        z = self.feature(x)
        if self.dueling:
            V = self.value(z)
            A = self.adv(z)
            Q = V + A - A.mean(dim=1, keepdim=True)
            return Q
        else:
            return self.head(z)


class DQNAgent:
    """标准 DQN（单网络），支持：action mask + PER（带 β 退火）+ Huber 损失 + 梯度裁剪"""
    def __init__(self, state_dim, action_dim, device_names=None,
                 learning_rate=5e-4, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.05,
                 buffer_size=50000, dueling=True, batch_size=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device_names = device_names or [f"设备{i + 1}" for i in range(action_dim)]
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size  # ✅ 默认改回 256 (原硬编码1024)
        self.name = "DQN"

        self.main_network = QNetwork(state_dim, action_dim, dueling=dueling).to(torch_device)
        self.optimizer = optim.Adam(self.main_network.parameters(), lr=learning_rate)
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size)

        # PER β 退火
        self.per_beta = 0.4
        self.per_beta_end = 1.0
        self.per_beta_inc = 0.0  # 将在训练入口设置
        self._train_steps = 0

        print(f"✅ DQN智能体初始化完成: 状态维度={state_dim}, 动作维度={action_dim}, Dueling={dueling}")

    def set_training_horizon(self, total_steps: int):
        """让 PER 的 β 从 0.4 平滑退火到 1.0（按总训练步数）"""
        self.per_beta_inc = (self.per_beta_end - self.per_beta) / max(1, int(total_steps))

    def save(self, filepath):
        torch.save(self.main_network.state_dict(), filepath)
        print(f"模型已保存到 {filepath}")

    def load(self, filepath):
        self.main_network.load_state_dict(torch.load(filepath, map_location=torch_device))
        print(f"模型已加载自 {filepath}")

    @torch.no_grad()
    def get_action(self, state, training=True, action_mask=None):
        # ε-greedy（带掩码）
        if training and np.random.rand() < self.epsilon:
            if isinstance(action_mask, torch.Tensor):
                valid_idx = torch.nonzero(action_mask, as_tuple=False).view(-1).cpu().numpy()
                if len(valid_idx) > 0:
                    return int(np.random.choice(valid_idx))
            return np.random.randint(self.action_dim)

        # 贪心选择（把非法动作置为极小值）
        q_values = self.main_network(state.unsqueeze(0)).squeeze(0)  # [A]
        if isinstance(action_mask, torch.Tensor):
            q_values = q_values.masked_fill(~action_mask.to(q_values.device), -1e9)
        return int(torch.argmax(q_values).item())

    def train(self):
        """单网络 DQN 训练（next-Q 来自同一网络；目标端也应用 next_mask）"""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        out = self.replay_buffer.sample(self.batch_size, beta=self.per_beta)
        if out[0] is None:
            return 0.0

        states, actions, rewards, next_states, dones, indices, weights, masks_pair = out
        cur_masks, next_masks = masks_pair  # [B, A] bool

        # Q(s, a)
        q = self.main_network(states)  # [B, A]
        q_selected = q.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

        with torch.no_grad():
            next_q = self.main_network(next_states)  # [B, A]
            if isinstance(next_masks, torch.Tensor):
                next_q = next_q.masked_fill(~next_masks, -1e9)
            next_q_max = next_q.max(dim=1).values  # [B]
            target = rewards + (1.0 - dones) * self.gamma * next_q_max  # [B]

        td = target - q_selected  # [B]

        # Huber + PER 权重
        loss_per = F.smooth_l1_loss(q_selected, target, reduction='none')
        loss = (weights * loss_per).mean()

        # 更新优先级
        new_pri = torch.abs(td).detach().cpu().numpy() + 1e-6
        self.replay_buffer.update_priorities(indices, new_pri)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.main_network.parameters(), 1.0)
        self.optimizer.step()

        # ε & β 退火
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        self.per_beta = min(self.per_beta_end, self.per_beta + self.per_beta_inc)
        self._train_steps += 1

        return float(loss.item())


class DDQNAgent:
    """Double DQN：主网选动作，目标网估值；支持 action mask + PER（β 退火）+ Huber"""
    def __init__(self, state_dim, action_dim, device_names=None, learning_rate=1e-4, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.05,
                 update_target_freq=1000, buffer_size=50000, dueling=True, use_per=True, batch_size=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device_names = device_names or [f"设备{i+1}" for i in range(action_dim)]
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.update_target_freq = update_target_freq
        self.batch_size = batch_size  # ✅ 默认改回 256 (原硬编码1024)
        self.use_per = use_per  # ✅ 消融实验新增

        self.main_network = QNetwork(state_dim, action_dim, dueling=dueling).to(torch_device)
        self.target_network = QNetwork(state_dim, action_dim, dueling=dueling).to(torch_device)
        self.update_target_network()

        self.optimizer = optim.Adam(self.main_network.parameters(), lr=learning_rate)
        # ✅ 消融实验: use_per=False 时退化为均匀回放，剥离 PER 的贡献
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size) if use_per else UniformReplayBuffer(buffer_size)
        self.train_step_counter = 0

        # PER β 退火
        self.per_beta = 0.4
        self.per_beta_end = 1.0
        self.per_beta_inc = 0.0

        print(f"✅ DDQN智能体初始化完成: 状态维度={state_dim}, 动作维度={action_dim}, Dueling={dueling}")

    def set_training_horizon(self, total_steps: int):
        self.per_beta_inc = (self.per_beta_end - self.per_beta) / max(1, int(total_steps))

    def get_action(self, state, training=True, action_mask=None):
        if training and np.random.rand() < self.epsilon:
            if isinstance(action_mask, torch.Tensor):
                valid_idx = torch.nonzero(action_mask, as_tuple=False).view(-1).cpu().numpy()
                return int(np.random.choice(valid_idx)) if len(valid_idx) > 0 else np.random.randint(self.action_dim)
            return np.random.randint(self.action_dim)
        else:
            with torch.no_grad():
                q = self.main_network(state.unsqueeze(0)).squeeze(0)
                if isinstance(action_mask, torch.Tensor):
                    q = q.masked_fill(~action_mask.to(q.device), -1e9)
                return int(torch.argmax(q).item())

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        (states, actions, rewards, next_states, dones,
         indices, weights, masks_pair) = self.replay_buffer.sample(self.batch_size, beta=self.per_beta)
        if states is None:
            return 0.0
        cur_masks, next_masks = masks_pair  # [B, A] bool

        # 当前 Q
        q = self.main_network(states)                      # [B, A]
        q_selected = q.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

        with torch.no_grad():
            # Double：主网选动作（带 next_mask），目标网估值
            q_next_main = self.main_network(next_states)   # [B, A]
            if isinstance(next_masks, torch.Tensor):
                q_next_main = q_next_main.masked_fill(~next_masks, -1e9)
            next_actions = torch.argmax(q_next_main, dim=1)  # [B]

            q_next_tgt = self.target_network(next_states)
            q_next_selected = q_next_tgt.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards + (1.0 - dones) * self.gamma * q_next_selected

        td = target - q_selected
        loss_per = F.smooth_l1_loss(q_selected, target, reduction='none')
        loss = (weights * loss_per).mean()

        new_pri = torch.abs(td).detach().cpu().numpy() + 1e-6
        self.replay_buffer.update_priorities(indices, new_pri)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.main_network.parameters(), 1.0)
        self.optimizer.step()

        self.train_step_counter += 1
        if self.train_step_counter % self.update_target_freq == 0:
            self.update_target_network()

        # ε & β 退火
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        self.per_beta = min(self.per_beta_end, self.per_beta + self.per_beta_inc)

        return float(loss.item())

    def save(self, filepath):
        torch.save(self.main_network.state_dict(), filepath)
        print(f"模型已保存到 {filepath}")

    def load(self, filepath):
        self.main_network.load_state_dict(torch.load(filepath, map_location=torch_device))
        self.update_target_network()
        print(f"模型已加载自 {filepath}")

    def update_target_network(self):
        self.target_network.load_state_dict(self.main_network.state_dict())


# ============ 新增: PPO 算法 (离散动作空间) ============
class PPOAgent:
    def __init__(self, state_dim, action_dim, device_names=None, learning_rate=3e-4, gamma=0.99,
                 epsilon_clip=0.2, k_epochs=4, update_timestep=500):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon_clip = epsilon_clip
        self.k_epochs = k_epochs
        self.update_timestep = update_timestep
        self.name = "PPO"

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        ).to(torch_device)

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1)
        ).to(torch_device)

        self.optimizer = optim.Adam([
            {'params': self.actor.parameters(), 'lr': learning_rate},
            {'params': self.critic.parameters(), 'lr': learning_rate}
        ])

        self.memory = {'states': [], 'actions': [], 'logprobs': [], 'rewards': [], 'is_terminals': [], 'masks': []}
        self.timestep_counter = 0
        self.temp_transition = None  # ✅ 暂存状态，防止无效 step 导致维度不对齐

    @torch.no_grad()
    def get_action(self, state, training=True, action_mask=None):
        logits = self.actor(state.unsqueeze(0)).squeeze(0)

        if isinstance(action_mask, torch.Tensor):
            logits = logits.masked_fill(~action_mask.to(logits.device), -1e9)

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()

        if training:
            mask_clone = action_mask.clone() if isinstance(action_mask, torch.Tensor) else torch.ones(self.action_dim,
                                                                                                      dtype=torch.bool,
                                                                                                      device=torch_device)
            # 暂存动作信息，等待环境确认分配后再 commit
            self.temp_transition = (state, action, dist.log_prob(action), mask_clone)

        return action.item()

    def commit_transition(self, reward, done, info=None):  # ✅ 新增 info=None 以保持接口兼容
        """✅ 只有环境真实分配了任务，才把该步动作写入记忆库"""
        if self.temp_transition is not None:
            self.memory['states'].append(self.temp_transition[0])
            self.memory['actions'].append(self.temp_transition[1])
            self.memory['logprobs'].append(self.temp_transition[2])
            self.memory['masks'].append(self.temp_transition[3])
            self.memory['rewards'].append(reward)
            self.memory['is_terminals'].append(done)
            self.temp_transition = None

    def train(self):
        self.timestep_counter += 1
        # 仅当收集到足够多真实分配的样本时才进行 PPO 更新
        if self.timestep_counter % self.update_timestep != 0 or len(self.memory['rewards']) == 0:
            return 0.0

        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.memory['rewards']), reversed(self.memory['is_terminals'])):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(torch_device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.memory['states']).detach()
        old_actions = torch.stack(self.memory['actions']).detach()
        old_logprobs = torch.stack(self.memory['logprobs']).detach()
        old_masks = torch.stack(self.memory['masks']).detach()

        total_loss = 0
        for _ in range(self.k_epochs):
            logits = self.actor(old_states)
            logits = logits.masked_fill(~old_masks, -1e9)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)

            logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            state_values = self.critic(old_states).squeeze()

            ratios = torch.exp(logprobs - old_logprobs)
            advantages = rewards - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.epsilon_clip, 1 + self.epsilon_clip) * advantages

            loss = -torch.min(surr1, surr2) + 0.5 * F.mse_loss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            total_loss += loss.mean().item()

        # 清空内存
        for key in self.memory:
            self.memory[key].clear()

        return total_loss / self.k_epochs

    def save(self, filepath):
        torch.save({'actor': self.actor.state_dict(), 'critic': self.critic.state_dict()}, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=torch_device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])


# ============ 新增: SAC 算法 (离散动作空间) 抗梯度爆炸版 ============
# ============ 新增: SAC 算法 (离散动作空间) 终极防爆版 ============
class SACAgent:
    def __init__(self, state_dim, action_dim, device_names=None, learning_rate=3e-4, gamma=0.99, tau=0.005,
                 buffer_size=50000, batch_size=256, target_entropy_ratio=0.4):
        """
        target_entropy_ratio: ✅ 新增可调参数(原来硬编码0.98)
            target_entropy = -log(1/action_dim) * target_entropy_ratio
            0.98 -> 目标熵接近理论最大值(近乎均匀随机的动作分布)，
                    在需要精确规避违规设备的硬约束场景下会强迫策略
                    始终保持高随机性，难以收敛出确定性强的好策略。
            0.4  -> 更低的目标熵，允许策略在训练后期变得更"尖锐"/确定，
                    更适合本环境这种有明确正确/错误动作(是否违反SLA)的
                    硬约束场景。默认改为 0.4，可按需要再调。
        batch_size: ✅ 从硬编码1024改为可调参数，默认改回256，
            与 DQNAgent/DDQNAgent 保持一致(此前论文Table 1/2用的就是256，
            1024是后来改大的，两者不一致会影响可复现性)。
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size  # ✅ 默认改回 256
        self.name = "SAC"

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        ).to(torch_device)

        self.q1 = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                nn.Linear(128, action_dim)).to(torch_device)
        self.q2 = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                nn.Linear(128, action_dim)).to(torch_device)
        self.target_q1 = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                       nn.Linear(128, action_dim)).to(torch_device)
        self.target_q2 = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                       nn.Linear(128, action_dim)).to(torch_device)
        self.target_q1.load_state_dict(self.q1.state_dict())
        self.target_q2.load_state_dict(self.q2.state_dict())

        # ✅ 用可调的 target_entropy_ratio 替代硬编码的 0.98
        self.target_entropy = -np.log((1.0 / action_dim)) * target_entropy_ratio
        self.log_alpha = torch.zeros(1, requires_grad=True, device=torch_device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=learning_rate)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=learning_rate)

        self.replay_buffer = PrioritizedReplayBuffer(buffer_size)
        self.alpha = self.log_alpha.exp()

    @torch.no_grad()
    def get_action(self, state, training=True, action_mask=None):
        logits = self.actor(state.unsqueeze(0)).squeeze(0)

        if isinstance(action_mask, torch.Tensor):
            logits = logits.masked_fill(~action_mask.to(logits.device), -1e9)

        logits = torch.clamp(logits, min=-1e9, max=1e4)
        probs = F.softmax(logits, dim=-1)

        if torch.isnan(probs).any():
            if isinstance(action_mask, torch.Tensor):
                probs = action_mask.float() / (action_mask.float().sum() + 1e-7)
            else:
                probs = torch.ones(self.action_dim, device=torch_device) / self.action_dim

        if training:
            dist = torch.distributions.Categorical(probs)
            return dist.sample().item()
        else:
            return torch.argmax(probs).item()

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones, indices, weights, masks_pair = self.replay_buffer.sample(
            self.batch_size)
        if states is None: return 0.0
        cur_masks, next_masks = masks_pair

        # ✅ 防爆盾 1：奖励缩放 (Reward Scaling)。将天价负分除以1000，防止 Q 值超出物理极值
        scaled_rewards = rewards * 0.001

        with torch.no_grad():
            next_logits = self.actor(next_states)
            if isinstance(next_masks, torch.Tensor):
                next_logits = next_logits.masked_fill(~next_masks, -1e9)
            next_logits = torch.clamp(next_logits, min=-1e9, max=1e4)
            next_probs = F.softmax(next_logits, dim=-1)

            # ✅ 防爆盾 2：截断极小值，防止 log(0) 产生 NaN
            next_probs_safe = torch.clamp(next_probs, 1e-8, 1.0)
            next_log_probs = torch.log(next_probs_safe)

            q1_next = self.target_q1(next_states)
            q2_next = self.target_q2(next_states)
            min_q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_probs
            v_next = (next_probs * min_q_next).sum(dim=1)
            q_target = scaled_rewards + (1 - dones) * self.gamma * v_next

        q1_val = self.q1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_val = self.q2(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        td_error = torch.abs(q_target - q1_val).detach().cpu().numpy()

        # ✅ 防爆盾 3：强行过滤 NaN 和 Infinity，保护经验回放池不崩溃
        td_error = np.nan_to_num(td_error, nan=1e-5, posinf=1e4, neginf=1e-5)
        td_error = np.clip(td_error, 0.0, 1e4)
        self.replay_buffer.update_priorities(indices, td_error + 1e-6)

        critic_loss = (weights * (F.smooth_l1_loss(q1_val, q_target, reduction='none') +
                                  F.smooth_l1_loss(q2_val, q_target, reduction='none'))).mean()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
        self.critic_optimizer.step()

        logits = self.actor(states)
        if isinstance(cur_masks, torch.Tensor):
            logits = logits.masked_fill(~cur_masks, -1e9)
        logits = torch.clamp(logits, min=-1e9, max=1e4)
        probs = F.softmax(logits, dim=-1)

        probs_safe = torch.clamp(probs, 1e-8, 1.0)
        log_probs = torch.log(probs_safe)

        q1_pi = self.q1(states).detach()
        q2_pi = self.q2(states).detach()
        min_q_pi = torch.min(q1_pi, q2_pi)

        actor_loss = (probs * (self.alpha.detach() * log_probs - min_q_pi)).sum(dim=1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (probs.detach() * log_probs.detach() + self.target_entropy).sum(dim=1)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # ✅ 防爆盾 4：强行夹断温度系数 alpha 的指数发散
        self.log_alpha.data = torch.clamp(self.log_alpha.data, -20.0, 2.0)
        self.alpha = self.log_alpha.exp()

        for param, target_param in zip(self.q1.parameters(), self.target_q1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.q2.parameters(), self.target_q2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return float(critic_loss.item())

    def save(self, filepath):
        torch.save({'actor': self.actor.state_dict(), 'q1': self.q1.state_dict(), 'q2': self.q2.state_dict()}, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=torch_device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.q1.load_state_dict(checkpoint['q1'])
        self.q2.load_state_dict(checkpoint['q2'])
        self.target_q1.load_state_dict(checkpoint['q1'])
        self.target_q2.load_state_dict(checkpoint['q2'])


# ============ 新增: PPO-Lagrangian 算法 (Constrained RL 标杆) ============
class PPOLagrangianAgent:
    def __init__(self, state_dim, action_dim, device_names=None, learning_rate=3e-4, gamma=0.99,
                 epsilon_clip=0.2, k_epochs=4, update_timestep=500, cost_limit=0.05):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon_clip = epsilon_clip
        self.k_epochs = k_epochs
        self.update_timestep = update_timestep
        self.cost_limit = cost_limit  # 目标违约率上限 (例如 5%)
        self.name = "PPO-Lagrangian"

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        ).to(torch_device)

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1)
        ).to(torch_device)

        # ✅ PPO-Lagrangian 的核心: 拉格朗日乘子 (Lagrange Multiplier)
        self.penalty_multiplier = 0.1  # 初始惩罚权重
        self.lr_lambda = 0.01  # 拉格朗日乘子的学习率

        self.optimizer = optim.Adam([
            {'params': self.actor.parameters(), 'lr': learning_rate},
            {'params': self.critic.parameters(), 'lr': learning_rate}
        ])

        self.memory = {'states': [], 'actions': [], 'logprobs': [], 'rewards': [], 'costs': [], 'is_terminals': [],
                       'masks': []}
        self.timestep_counter = 0
        self.temp_transition = None

    @torch.no_grad()
    def get_action(self, state, training=True, action_mask=None):
        logits = self.actor(state.unsqueeze(0)).squeeze(0)

        if isinstance(action_mask, torch.Tensor):
            logits = logits.masked_fill(~action_mask.to(logits.device), -1e9)

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()

        if training:
            mask_clone = action_mask.clone() if isinstance(action_mask, torch.Tensor) else torch.ones(self.action_dim,
                                                                                                      dtype=torch.bool,
                                                                                                      device=torch_device)
            self.temp_transition = (state, action, dist.log_prob(action), mask_clone)

        return action.item()

    def commit_transition(self, reward, done, info=None):
        if self.temp_transition is not None:
            self.memory['states'].append(self.temp_transition[0])
            self.memory['actions'].append(self.temp_transition[1])
            self.memory['logprobs'].append(self.temp_transition[2])
            self.memory['masks'].append(self.temp_transition[3])

            # ✅ 从环境的 info 中提取 SLA 是否违约，作为拉格朗日的 Cost (违约成本)
            cost = 1.0 if (info and info.get('delay_norm', 0) > 1.0) else 0.0

            self.memory['rewards'].append(reward)
            self.memory['costs'].append(cost)
            self.memory['is_terminals'].append(done)
            self.temp_transition = None

    def train(self):
        self.timestep_counter += 1
        if self.timestep_counter % self.update_timestep != 0 or len(self.memory['rewards']) == 0:
            return 0.0

        # ============ PPO-Lagrangian 核心约束优化逻辑 ============
        # 1. 计算当前周期的平均违约成本
        mean_cost = np.mean(self.memory['costs'])

        # 2. 动态更新拉格朗日乘子 (梯度上升法)
        self.penalty_multiplier = max(0.0, self.penalty_multiplier + self.lr_lambda * (mean_cost - self.cost_limit))

        # 3. 计算结合了拉格朗日乘子的复合奖励 (Penalized Reward)
        penalized_rewards = []
        for r, c in zip(self.memory['rewards'], self.memory['costs']):
            penalized_rewards.append(r - self.penalty_multiplier * c * 100.0)  # 乘以100用于尺度对齐

        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(penalized_rewards), reversed(self.memory['is_terminals'])):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(torch_device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.memory['states']).detach()
        old_actions = torch.stack(self.memory['actions']).detach()
        old_logprobs = torch.stack(self.memory['logprobs']).detach()
        old_masks = torch.stack(self.memory['masks']).detach()

        total_loss = 0
        for _ in range(self.k_epochs):
            logits = self.actor(old_states)
            logits = logits.masked_fill(~old_masks, -1e9)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)

            logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            state_values = self.critic(old_states).squeeze()

            ratios = torch.exp(logprobs - old_logprobs)
            advantages = rewards - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.epsilon_clip, 1 + self.epsilon_clip) * advantages

            loss = -torch.min(surr1, surr2) + 0.5 * F.mse_loss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            total_loss += loss.mean().item()

        for key in self.memory:
            self.memory[key].clear()

        return total_loss / self.k_epochs

    def save(self, filepath):
        torch.save(
            {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(), 'lambda': self.penalty_multiplier},
            filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=torch_device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.penalty_multiplier = checkpoint.get('lambda', 0.1)
# ============ 训练函数(增强版:记录功耗) ============
def train_agent_with_config(config, save_config=True):
    """
    使用配置对象训练智能体（DDQN）
    """
    config.print_config()

    # 保存配置
    if save_config:
        config_path = f"{config.save_path}_config.json"
        save_config_to_file(config, config_path)

    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]
    agent = DDQNAgent(env.state_dim, env.action_dim, device_names=device_names)

    # --- ε 退火重设：在前 60% 步数退到 epsilon_min ---
    total_anneal_steps = int(config.episodes * config.max_steps * 0.6)
    agent.epsilon_decay = float(np.exp(np.log(agent.epsilon_min / agent.epsilon) / max(1, total_anneal_steps)))
    # --- PER β 退火步数设置（到全程结束退到 1.0） ---
    agent.set_training_horizon(config.episodes * config.max_steps)

    history = {
        'episode_rewards': [], 'avg_wait_times': [], 'episode_lengths': [],
        'losses': [], 'device_usage': [], 'total_energy': [], 'avg_delay': [],
        'channel_states': []
    }

    best_reward = float('-inf')

    print(f"\n{'=' * 60}")
    print(f"开始训练 - 总轮数: {config.episodes}")
    print(f"{'=' * 60}\n")

    for episode in range(1, config.episodes + 1):
        state = env.reset()
        total_reward = 0.0
        losses = []
        device_usage = {i: 0 for i in range(env.action_dim)}
        episode_energy = 0.0
        channel_stats = {'wired': 0, 'good': 0, 'medium': 0, 'bad': 0}

        for step in range(config.max_steps):
            mask = env.get_action_mask()
            action = agent.get_action(state, training=True, action_mask=mask)

            next_state, reward, done, info = env.step(action)
            next_mask = env.get_action_mask()

            if info.get('allocated', False):
                # 写回放 + 训练
                agent.replay_buffer.add(state, action, reward, next_state, done, mask, next_mask)
                loss = agent.train()
                if loss != 0:
                    losses.append(loss)

                # ✅ 训练能耗/设备使用/信道统计
                episode_energy += info.get('total_energy', 0.0)
                device_usage[action] += 1
                ch = info.get('channel_state', None)
                if ch in channel_stats:
                    channel_stats[ch] += 1

            state = next_state
            total_reward += reward

            if episode % config.render_interval == 0 and step % 100 == 0:
                env.render()

            if done:
                break

        # 记录历史
        history['episode_rewards'].append(total_reward)
        if env.total_tasks > 0:
            avg_wait_time = env.total_wait_time / env.total_tasks
        else:
            avg_wait_time = 0.0
        history['avg_wait_times'].append(avg_wait_time)
        history['avg_delay'].append(avg_wait_time)
        history['episode_lengths'].append(step + 1)
        history['losses'].append(np.mean(losses) if losses else 0.0)
        history['device_usage'].append(device_usage)
        history['total_energy'].append(episode_energy)
        history['channel_states'].append(channel_stats)

        # 打印进度（每10回合）
        if episode % 10 == 0:
            device_str = " | ".join([f"{device_names[i]}: {device_usage[i]}" for i in range(env.action_dim)])
            print(f"[DDQN] Episode {episode:4d}/{config.episodes} | "
                  f"Reward: {total_reward:8.2f} | AvgWait: {avg_wait_time:6.2f}s | "
                  f"Energy: {episode_energy:8.1f}J | Steps: {step+1:4d} | ε: {agent.epsilon:.4f}")
            print(f"             设备使用: {device_str}")
            total_obs = sum(channel_stats.values())
            if total_obs > 0:
                channel_dist = {k: f"{v / total_obs * 100:.1f}%"
                                for k, v in channel_stats.items() if v > 0}
                print(f"             信道分布: {channel_dist}")
            if episode >= 10:
                recent_rewards = history['episode_rewards'][-10:]
                recent_waits = history['avg_wait_times'][-10:]
                recent_energy = history['total_energy'][-10:]
                print(f"             最近10轮均值: Reward={np.mean(recent_rewards):.2f}, "
                      f"Wait={np.mean(recent_waits):.2f}s, Energy={np.mean(recent_energy):.1f}J")
            print()

        # 保存最佳
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(f"{config.save_path}_best.pt")
            print(f"✅ 新的最佳模型! Reward: {total_reward:.2f}")

        # 定期保存
        if episode % 200 == 0:
            agent.save(f"{config.save_path}_{episode}.pt")
            print(f"📦 已保存检查点: {config.save_path}_{episode}.pt")

    agent.save(f"{config.save_path}_final.pt")
    print(f"\n{'=' * 60}")
    print(f"训练完成! 最终模型已保存到 {config.save_path}_final.pt")
    print(f"最佳奖励: {best_reward:.2f}")
    print(f"{'=' * 60}\n")

    return history




def train_other_algorithms_with_existing_ddqn(ddqn_model_path, ddqn_config_path):
    """
    使用已训练DDQN的配置训练其他算法,并进行对比

    参数:
    ddqn_model_path: 已训练的DDQN模型路径
    ddqn_config_path: DDQN训练时使用的配置文件路径

    返回:
    all_results: 所有算法的评估结果
    training_histories: 训练历史
    """

    # 1. 加载DDQN的配置
    print("\n" + "=" * 80)
    print("加载已训练DDQN的配置...")
    print("=" * 80)

    config = load_config_from_file(ddqn_config_path)
    config.print_config()

    # 2. 创建环境
    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]

    # 3. 加载已训练的DDQN
    print("\n" + "=" * 80)
    print("加载已训练的DDQN模型...")
    print("=" * 80)

    ddqn_agent = DDQNAgent(env.state_dim, env.action_dim, device_names=device_names)
    ddqn_agent.load(ddqn_model_path)
    ddqn_agent.epsilon = 0.0  # 评估模式
    print(f"✅ DDQN模型已从 {ddqn_model_path} 加载")

    # 4. 准备所有算法
    algorithms = {}
    training_histories = {}

    # 4.1 已训练的DDQN
    algorithms['DDQN(已训练)'] = {
        'agent': ddqn_agent,
        'type': 'rl',
        'trained': True
    }

    # 4.2 传统调度算法(不需要训练)
    print("\n" + "=" * 80)
    print("准备传统调度算法...")
    print("=" * 80)

    baselines = [
        RoundRobinScheduler(env.action_dim),
        RandomScheduler(env.action_dim),
        ShortestQueueScheduler(env.action_dim),
        LoadBalancingScheduler(env.action_dim),
        PriorityAwareScheduler(env.action_dim, config.num_servers)
    ]

    for baseline in baselines:
        algorithms[baseline.name] = {
            'agent': baseline,
            'type': 'baseline',
            'trained': True
        }
        print(f"✅ {baseline.name} 已准备")

    # 4.3 其他深度强化学习算法(需要训练,使用相同配置)
    print("\n" + "=" * 80)
    print("准备其他深度强化学习算法(将使用相同配置训练)...")
    print("=" * 80)

    rl_algorithms_to_train = [
        ('DQN', DQNAgent(env.state_dim, env.action_dim, device_names)),
        # 可以添加更多算法,例如:
        # ('A3C', A3CAgent(env.state_dim, env.action_dim, device_names)),
        # ('PPO', PPOAgent(env.state_dim, env.action_dim, device_names)),
    ]

    for name, agent in rl_algorithms_to_train:
        algorithms[name] = {
            'agent': agent,
            'type': 'rl',
            'trained': False
        }
        print(f"✅ {name} 已准备")

    # 5. 训练未训练的深度强化学习算法
    print("\n" + "=" * 80)
    print("开始训练其他深度强化学习算法(使用与DDQN相同的配置)...")
    print("=" * 80)

    for name, algo_info in algorithms.items():
        if algo_info['type'] == 'rl' and not algo_info['trained']:
            print(f"\n{'=' * 60}")
            print(f"训练 {name}...")
            print(f"  使用配置: episodes={config.episodes}, max_steps={config.max_steps}")
            print(f"  奖励权重: α_delay={config.alpha_delay}, α_energy={config.alpha_energy}")
            print(f"{'=' * 60}")

            agent = algo_info['agent']
            history = train_rl_agent(agent, env, config, name)
            training_histories[name] = history

            # 保存模型
            model_save_path = f"{config.save_path}_{name}_final.pt"
            agent.save(model_save_path)
            algorithms[name]['trained'] = True

            print(f"✅ {name} 训练完成,模型已保存到 {model_save_path}\n")

    # 6. 评估所有算法
    print("\n" + "=" * 80)
    print("评估所有算法...")
    print("=" * 80)

    all_results = {}
    eval_episodes = 20  # 评估轮数

    for name, algo_info in algorithms.items():
        print(f"\n评估 {name}...")

        agent = algo_info['agent']
        algo_type = algo_info['type']

        if algo_type == 'baseline':
            agent.reset()

        results = evaluate_algorithm(agent, env, eval_episodes, algo_type)
        all_results[name] = results

        # 打印评估结果
        avg_reward = np.mean(results['episode_rewards'])
        avg_delay = np.mean(results['avg_delay'])
        avg_energy = np.mean(results['total_energy'])
        avg_tasks = np.mean(results['completed_tasks'])

        print(f"  平均奖励: {avg_reward:.2f}")
        print(f"  平均时延: {avg_delay:.2f}s")
        print(f"  平均功耗: {avg_energy:.1f}J")
        print(f"  完成任务: {avg_tasks:.1f}")

    # 7. 可视化对比
    plot_algorithm_comparison(all_results, training_histories, config)

    # 8. 保存对比结果
    save_comparison_results(all_results, f"{config.save_path}_comparison.json")

    return all_results, training_histories


# ============ 新增:保存对比结果 ============
def save_comparison_results(all_results, filepath):
    """保存对比结果到JSON文件"""
    summary = {}

    for name, results in all_results.items():
        summary[name] = {
            'avg_reward': float(np.mean(results['episode_rewards'])),
            'avg_delay': float(np.mean(results['avg_delay'])),
            'avg_energy': float(np.mean(results['total_energy'])),
            'avg_tasks': float(np.mean(results['completed_tasks'])),
            'std_reward': float(np.std(results['episode_rewards'])),
            'std_delay': float(np.std(results['avg_delay'])),
            'std_energy': float(np.std(results['total_energy']))
        }

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(f"\n✅ 对比结果已保存到 {filepath}")


# ============ 新增:仅评估模式(不训练新算法) ============
def evaluate_with_existing_ddqn_only(ddqn_model_path, ddqn_config_path):
    """
    仅评估:加载已训练的DDQN,与传统算法对比(不训练新的深度强化学习算法)

    参数:
    ddqn_model_path: 已训练的DDQN模型路径
    ddqn_config_path: DDQN训练时使用的配置文件路径

    返回:
    all_results: 所有算法的评估结果
    """

    # 1. 加载配置
    print("\n" + "=" * 80)
    print("加载已训练DDQN的配置...")
    print("=" * 80)

    config = load_config_from_file(ddqn_config_path)
    config.print_config()

    # 2. 创建环境
    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]

    # 3. 加载DDQN
    print("\n" + "=" * 80)
    print("加载已训练的DDQN模型...")
    print("=" * 80)

    ddqn_agent = DDQNAgent(env.state_dim, env.action_dim, device_names=device_names)
    ddqn_agent.load(ddqn_model_path)
    ddqn_agent.epsilon = 0.0
    print(f"✅ DDQN模型已加载")

    # 4. 准备算法
    algorithms = {
        'DDQN(已训练)': {
            'agent': ddqn_agent,
            'type': 'rl'
        }
    }

    # 添加传统算法
    baselines = [
        RoundRobinScheduler(env.action_dim),
        RandomScheduler(env.action_dim),
        ShortestQueueScheduler(env.action_dim),
        LoadBalancingScheduler(env.action_dim),
        PriorityAwareScheduler(env.action_dim, config.num_servers)
    ]

    for baseline in baselines:
        algorithms[baseline.name] = {
            'agent': baseline,
            'type': 'baseline'
        }

    # 5. 评估所有算法
    print("\n" + "=" * 80)
    print("评估所有算法...")
    print("=" * 80)

    all_results = {}
    eval_episodes = 20

    for name, algo_info in algorithms.items():
        print(f"\n评估 {name}...")

        agent = algo_info['agent']
        algo_type = algo_info['type']

        if algo_type == 'baseline':
            agent.reset()

        results = evaluate_algorithm(agent, env, eval_episodes, algo_type)
        all_results[name] = results

        avg_reward = np.mean(results['episode_rewards'])
        avg_delay = np.mean(results['avg_delay'])
        avg_energy = np.mean(results['total_energy'])

        print(f"  平均奖励: {avg_reward:.2f}")
        print(f"  平均时延: {avg_delay:.2f}s")
        print(f"  平均功耗: {avg_energy:.1f}J")

    # 6. 可视化(只有评估结果,没有训练曲线)
    plot_evaluation_comparison(all_results, config)

    # 7. 保存结果
    save_comparison_results(all_results, f"{config.save_path}_evaluation_comparison.json")

    return all_results


# ============ 新增:评估对比可视化(无训练曲线) ============
def plot_evaluation_comparison(all_results, config):
    """可视化评估对比(不包含训练曲线)"""

    fig = plt.figure(figsize=(18, 10))

    algorithm_names = list(all_results.keys())
    n_algorithms = len(algorithm_names)
    colors = plt.cm.tab20(np.linspace(0, 1, n_algorithms))

    # 1. 平均奖励对比
    plt.subplot(2, 3, 1)
    avg_rewards = [np.mean(all_results[name]['episode_rewards'])
                   for name in algorithm_names]
    std_rewards = [np.std(all_results[name]['episode_rewards'])
                   for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_rewards, yerr=std_rewards,
                   color=colors, alpha=0.7, capsize=5)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均奖励对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均奖励')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_rewards)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    # 2. 平均时延对比
    plt.subplot(2, 3, 2)
    avg_delays = [np.mean(all_results[name]['avg_delay'])
                  for name in algorithm_names]
    std_delays = [np.std(all_results[name]['avg_delay'])
                  for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_delays, yerr=std_delays,
                   color=colors, alpha=0.7, capsize=5)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均时延对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均时延 (秒)')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_delays)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.2f}s', ha='center', va='bottom', fontsize=9)

    # 3. 平均功耗对比
    plt.subplot(2, 3, 3)
    avg_energies = [np.mean(all_results[name]['total_energy'])
                    for name in algorithm_names]
    std_energies = [np.std(all_results[name]['total_energy'])
                    for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_energies, yerr=std_energies,
                   color=colors, alpha=0.7, capsize=5)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均功耗对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均功耗 (焦耳)')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_energies)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}J', ha='center', va='bottom', fontsize=9)

    # 4. 完成任务数对比
    plt.subplot(2, 3, 4)
    avg_tasks = [np.mean(all_results[name]['completed_tasks'])
                 for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_tasks, color=colors, alpha=0.7)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均完成任务数', fontsize=14, fontweight='bold')
    plt.ylabel('任务数')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_tasks)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    # 5. 时延-功耗权衡散点图
    plt.subplot(2, 3, 5)
    for i, name in enumerate(algorithm_names):
        delay = avg_delays[i]
        energy = avg_energies[i]
        plt.scatter(delay, energy, s=200, c=[colors[i]],
                    alpha=0.7, edgecolors='black', linewidth=2)
        plt.annotate(name, (delay, energy), fontsize=9,
                     xytext=(5, 5), textcoords='offset points')
    plt.xlabel('平均时延 (秒)')
    plt.ylabel('平均功耗 (焦耳)')
    plt.title('时延-功耗权衡', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # 6. 综合性能雷达图
    ax = plt.subplot(2, 3, 6, projection='polar')

    # 归一化指标
    metrics = {
        '奖励': avg_rewards,
        '时延': [1 / d if d > 0 else 0 for d in avg_delays],
        '功耗': [1 / e if e > 0 else 0 for e in avg_energies],
        '任务数': avg_tasks
    }

    normalized_metrics = {}
    for key, values in metrics.items():
        max_val = max(values) if max(values) > 0 else 1
        normalized_metrics[key] = [v / max_val for v in values]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    for i, name in enumerate(algorithm_names):
        values = [normalized_metrics[key][i] for key in metrics.keys()]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2,
                label=name, color=colors[i])
        ax.fill(angles, values, alpha=0.15, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(list(metrics.keys()))
    ax.set_ylim(0, 1)
    plt.title('综合性能对比(归一化)', fontsize=14, fontweight='bold', pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig('evaluation_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✅ 评估对比图表已保存到 evaluation_comparison.png")
    plt.show()

    # 打印表格
    print_comparison_table(all_results, algorithm_names)

def get_preset_config(preset_name):
    """
    获取预设配置

    可选预设:
    - 'default': 默认配置
    - 'small': 小规模实验(快速测试)
    - 'large': 大规模实验
    - 'energy_focused': 功耗优先
    - 'delay_focused': 时延优先
    - 'balanced': 均衡配置
    """
    presets = {
        'default': ExperimentConfig(),

        'small': ExperimentConfig(
            num_boards=2,
            num_servers=1,
            episodes=500,
            max_steps=500,
            wireless_ratio=0.3
        ),

        'large': ExperimentConfig(
            num_boards=5,
            num_servers=2,
            episodes=3000,
            max_steps=1500,
            wireless_ratio=0.6
        ),

        'energy_focused': ExperimentConfig(
            alpha_delay=0.5,
            alpha_energy=2.0,  # 功耗权重提高
            wireless_ratio=0.7
        ),

        'delay_focused': ExperimentConfig(
            alpha_delay=2.0,  # 时延权重提高
            alpha_energy=0.3,
            wireless_ratio=0.3
        ),

        'balanced': ExperimentConfig(
            alpha_delay=1.0,
            alpha_energy=1.0,  # 时延和功耗权重相同
            wireless_ratio=0.5
        )
    }

    if preset_name not in presets:
        print(f"⚠️ 未知预设'{preset_name}',使用默认配置")
        return presets['default']

    return presets[preset_name]


class BaselineScheduler:
    """传统调度算法基类"""

    def __init__(self, num_devices):
        self.num_devices = num_devices
        self.name = "Base"

    def select_action(self, state, env):
        """选择动作(设备索引)"""
        raise NotImplementedError

    def reset(self):
        """重置调度器状态"""
        pass


class RoundRobinScheduler(BaselineScheduler):
    """轮询调度"""

    def __init__(self, num_devices):
        super().__init__(num_devices)
        self.name = "轮询(Round Robin)"
        self.current_device = 0

    def select_action(self, state, env):
        action = self.current_device
        self.current_device = (self.current_device + 1) % self.num_devices
        return action

    def reset(self):
        self.current_device = 0


class RandomScheduler(BaselineScheduler):
    """随机调度"""

    def __init__(self, num_devices):
        super().__init__(num_devices)
        self.name = "随机(Random)"

    def select_action(self, state, env):
        return random.randint(0, self.num_devices - 1)


class ShortestQueueScheduler(BaselineScheduler):
    """最短队列优先"""

    def __init__(self, num_devices):
        super().__init__(num_devices)
        self.name = "最短队列(Shortest Queue)"

    def select_action(self, state, env):
        # ✅ 可能需要考虑当前正在执行的任务
        queue_lengths = []
        for device in env.devices:
            length = len(device.task_queue)
            # ✅ 如果设备正在执行任务,也应该算入负载
            if device.current_task is not None:
                length += 1
            queue_lengths.append(length)
        return np.argmin(queue_lengths)


class LoadBalancingScheduler(BaselineScheduler):
    """负载均衡(考虑当前任务+队列)"""

    def __init__(self, num_devices):
        super().__init__(num_devices)
        self.name = "负载均衡(Load Balancing)"

    def select_action(self, state, env):
        loads = []
        for device in env.devices:
            load = device.remaining_time
            for task in device.task_queue:
                load += task.get_execution_time(device.name)

            # ✅ 考虑传输时间
            if env.current_task:
                trans_time = device.calculate_transmission_time(env.current_task.data_size)
                load += trans_time

            loads.append(load)
        return np.argmin(loads)


class PriorityAwareScheduler(BaselineScheduler):
    """优先级感知调度(高优先级任务分配给服务器)"""

    def __init__(self, num_devices, num_servers=1):
        super().__init__(num_devices)
        self.name = "优先级感知(Priority Aware)"
        self.num_servers = num_servers

    def select_action(self, state, env):
        if env.current_task is None:
            return 0

        # 高优先级任务(4-5)优先分配给服务器
        if env.current_task.priority >= 4 and self.num_servers > 0:
            # 选择服务器中负载最小的
            server_loads = []
            for i in range(self.num_servers):
                device = env.devices[i]
                load = device.remaining_time + sum(
                    task.get_execution_time(device.name)
                    for task in device.task_queue
                )
                server_loads.append(load)
            return np.argmin(server_loads)
        else:
            # 低优先级任务分配给开发板
            board_loads = []
            for i in range(self.num_servers, self.num_devices):
                device = env.devices[i]
                load = device.remaining_time + sum(
                    task.get_execution_time(device.name)
                    for task in device.task_queue
                )
                board_loads.append(load)
            return self.num_servers + np.argmin(board_loads)


def evaluate_algorithm(algorithm, env, episodes=10, algorithm_type='rl'):
    """
    统一评估算法 (增加了 SLA 违约率统计)
    """
    results = {
        'episode_rewards': [],
        'avg_wait_times': [],
        'completed_tasks': [],
        'total_energy': [],
        'sla_violation_rate': [],  # ✅ 新增：SLA 违约率
    }

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        episode_energy = 0.0

        # 统计本轮的违约情况
        total_tasks_assigned = 0
        sla_violations = 0

        for step in range(env.max_steps):
            # 选择动作
            if algorithm_type == 'rl':
                mask = env.get_action_mask()
                action = algorithm.get_action(state, training=False, action_mask=mask)
            else:
                action = algorithm.select_action(state, env)

            next_state, reward, done, info = env.step(action)
            state = next_state
            total_reward += reward

            # ✅ 统计违约
            if info.get('allocated', False):
                total_tasks_assigned += 1
                if 'total_energy' in info:
                    episode_energy += info['total_energy']

                # 检查是否违约 (delay_norm > 1.0 表示超时)
                if info.get('delay_norm', 0) > 1.0:
                    sla_violations += 1

            if done:
                break

        # 记录结果
        results['episode_rewards'].append(total_reward)

        if env.total_tasks > 0:
            results['avg_wait_times'].append(env.total_wait_time / env.total_tasks)
        else:
            results['avg_wait_times'].append(0)

        results['completed_tasks'].append(len(env.completed_tasks))
        results['total_energy'].append(episode_energy)

        # ✅ 计算违约率
        if total_tasks_assigned > 0:
            violation_rate = (sla_violations / total_tasks_assigned) * 100.0
        else:
            violation_rate = 0.0
        results['sla_violation_rate'].append(violation_rate)

    return results


# ============ 在原代码中添加:训练所有算法的函数 ============
def train_all_algorithms(config):
    """
    训练所有深度强化学习算法并评估所有算法(包括传统算法)

    参数:
    config: ExperimentConfig对象

    返回:
    all_results: 所有算法的评估结果
    """
    config.print_config()

    # 1. 创建环境
    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]

    # 2. 定义所有算法
    algorithms = {}

    # 2.1 传统调度算法(不需要训练)
    print("\n" + "=" * 80)
    print("准备传统调度算法...")
    print("=" * 80)

    baselines = [
        RoundRobinScheduler(env.action_dim),
        RandomScheduler(env.action_dim),
        ShortestQueueScheduler(env.action_dim),
        LoadBalancingScheduler(env.action_dim),
        PriorityAwareScheduler(env.action_dim, config.num_servers)
    ]

    for baseline in baselines:
        algorithms[baseline.name] = {
            'agent': baseline,
            'type': 'baseline',
            'trained': True  # 传统算法不需要训练
        }
        print(f"✅ {baseline.name} 已准备")

    # 2.2 深度强化学习算法(需要训练)
    print("\n" + "=" * 80)
    print("准备深度强化学习算法...")
    print("=" * 80)

    rl_algorithms = [
        ('DQN', DQNAgent(env.state_dim, env.action_dim, device_names)),
        ('DDQN', DDQNAgent(env.state_dim, env.action_dim, device_names))
    ]

    for name, agent in rl_algorithms:
        algorithms[name] = {
            'agent': agent,
            'type': 'rl',
            'trained': False
        }
        print(f"✅ {name} 已准备")

    # 3. 训练深度强化学习算法
    print("\n" + "=" * 80)
    print("开始训练深度强化学习算法...")
    print("=" * 80)

    training_histories = {}

    for name, algo_info in algorithms.items():
        if algo_info['type'] == 'rl' and not algo_info['trained']:
            print(f"\n{'=' * 60}")
            print(f"训练 {name}...")
            print(f"{'=' * 60}")

            agent = algo_info['agent']
            history = train_rl_agent(agent, env, config, name)
            training_histories[name] = history

            # 保存模型
            agent.save(f"{config.save_path}_{name}_final.pt")
            algorithms[name]['trained'] = True

            print(f"✅ {name} 训练完成\n")

    # 4. 评估所有算法
    print("\n" + "=" * 80)
    print("评估所有算法...")
    print("=" * 80)

    all_results = {}
    eval_episodes = 20  # 评估轮数

    for name, algo_info in algorithms.items():
        print(f"\n评估 {name}...")

        agent = algo_info['agent']
        algo_type = algo_info['type']

        if algo_type == 'baseline':
            agent.reset()

        results = evaluate_algorithm(agent, env, eval_episodes, algo_type)
        all_results[name] = results

        # 打印评估结果
        avg_reward = np.mean(results['episode_rewards'])
        avg_delay = np.mean(results['avg_delay'])
        avg_energy = np.mean(results['total_energy'])

        print(f"  平均奖励: {avg_reward:.2f}")
        print(f"  平均时延: {avg_delay:.2f}s")
        print(f"  平均功耗: {avg_energy:.1f}J")

    # 5. 可视化对比
    plot_algorithm_comparison(all_results, training_histories, config)

    return all_results, training_histories


def train_rl_agent(agent, env, config, agent_name):
    """训练单个强化学习智能体（DQN / SAC / PPO 均完美兼容）"""

    # 保存该算法的配置
    config_save_path = f"{config.save_path}_{agent_name}_config.json"
    save_config_to_file(config, config_save_path)

    # --- ε 退火：前 60% 步数退到 epsilon_min ---
    total_anneal_steps = int(config.episodes * config.max_steps * 0.6)
    if hasattr(agent, 'epsilon') and hasattr(agent, 'epsilon_min'):
        agent.epsilon_decay = float(np.exp(np.log(agent.epsilon_min / agent.epsilon) / max(1, total_anneal_steps)))
    # --- PER β 退火步数设置 ---
    if hasattr(agent, 'set_training_horizon'):
        agent.set_training_horizon(config.episodes * config.max_steps)

    history = {'episode_rewards': [], 'avg_wait_times': [], 'total_energy': [], 'losses': []}

    for episode in range(1, config.episodes + 1):
        state = env.reset()
        total_reward = 0.0
        losses = []
        episode_energy = 0.0

        for step in range(config.max_steps):
            mask = env.get_action_mask()
            action = agent.get_action(state, training=True, action_mask=mask)

            next_state, reward, done, info = env.step(action)
            next_mask = env.get_action_mask()

            if info.get('allocated', False):
                # ============ ✅ 降低 GPU 通信频率，成倍加速 ============
                if hasattr(agent, 'replay_buffer'):
                    agent.replay_buffer.add(state, action, reward, next_state, done, mask, next_mask)
                    # 每攒 4 个经验，才让 GPU 并行猛练 1 次 (配合 1024 的 Batch Size 效果极佳)
                    if step % 4 == 0:
                        loss = agent.train()
                        if loss != 0:
                            losses.append(loss)
                elif hasattr(agent, 'commit_transition'):
                    agent.commit_transition(reward, done, info=info)
                    loss = agent.train()
                    if loss != 0:
                        losses.append(loss)
                # ✅ 训练能耗累计
                episode_energy += info.get('total_energy', 0.0)

            state = next_state
            total_reward += reward

            if done:
                break

        # 记录历史
        history['episode_rewards'].append(total_reward)
        if env.total_tasks > 0:
            history['avg_wait_times'].append(env.total_wait_time / env.total_tasks)
        else:
            history['avg_wait_times'].append(0.0)
        history['total_energy'].append(episode_energy)
        history['losses'].append(np.mean(losses) if losses else 0.0)

        # 打印进度
        if episode % 100 == 0:
            recent_rewards = history['episode_rewards'][-50:]
            recent_delays = history['avg_wait_times'][-50:]
            recent_energy = history['total_energy'][-50:]
            print(f"[{agent_name}] Episode {episode}/{config.episodes} | "
                  f"Reward: {np.mean(recent_rewards):.2f} | "
                  f"Delay: {np.mean(recent_delays):.2f}s | "
                  f"Energy: {np.mean(recent_energy):.1f}J | "
                  f"ε: {getattr(agent, 'epsilon', 0.0):.4f}")

    return history


import math

def configure_epsilon_by_horizon(agent, config, frac=0.8):
    """
    按总训练步数自动设置 ε 退火：
    - 在总步数的 frac（默认 80%）时从 1.0 退到 epsilon_min
    - 剩余 20% 步数维持 epsilon_min 稳定收敛
    """
    total_steps = int(config.episodes * config.max_steps / max(1, config.task_allocation_interval))
    anneal_steps = max(1, int(total_steps * frac))
    agent.epsilon = 1.0
    agent.epsilon_min = getattr(agent, 'epsilon_min', 0.05)
    agent.epsilon_decay = math.exp(math.log(agent.epsilon_min / agent.epsilon) / anneal_steps)
    print(f"✅ ε 退火: total_steps≈{total_steps}, anneal_steps={anneal_steps}, "
          f"epsilon_decay={agent.epsilon_decay:.8f}, epsilon_min={agent.epsilon_min}")


# ============ 在原代码中添加:对比可视化函数 ============
def plot_algorithm_comparison(all_results, training_histories, config):
    """可视化所有算法的对比结果"""

    fig = plt.figure(figsize=(20, 12))

    algorithm_names = list(all_results.keys())
    n_algorithms = len(algorithm_names)
    colors = plt.cm.tab20(np.linspace(0, 1, n_algorithms))

    # 1. 平均奖励对比
    plt.subplot(2, 3, 1)
    avg_rewards = [np.mean(all_results[name]['episode_rewards'])
                   for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_rewards, color=colors, alpha=0.7)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均奖励对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均奖励')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_rewards)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    # 2. 平均时延对比
    plt.subplot(2, 3, 2)
    avg_delays = [np.mean(all_results[name]['avg_delay'])
                  for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_delays, color=colors, alpha=0.7)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均时延对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均时延 (秒)')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_delays)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.2f}s', ha='center', va='bottom', fontsize=9)

    # 3. 平均功耗对比
    plt.subplot(2, 3, 3)
    avg_energies = [np.mean(all_results[name]['total_energy'])
                    for name in algorithm_names]
    bars = plt.bar(range(n_algorithms), avg_energies, color=colors, alpha=0.7)
    plt.xticks(range(n_algorithms), algorithm_names, rotation=45, ha='right')
    plt.title('平均功耗对比', fontsize=14, fontweight='bold')
    plt.ylabel('平均功耗 (焦耳)')
    plt.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars, avg_energies)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}J', ha='center', va='bottom', fontsize=9)

    # 4. 训练曲线对比(仅RL算法)
    plt.subplot(2, 3, 4)
    window = 50
    for name in training_histories.keys():
        history = training_histories[name]
        smoothed = pd.Series(history['episode_rewards']).rolling(window=window).mean()
        plt.plot(smoothed, label=name, linewidth=2)
    plt.title('训练奖励曲线', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('平滑奖励')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 5. 时延-功耗权衡散点图
    plt.subplot(2, 3, 5)
    for i, name in enumerate(algorithm_names):
        delay = avg_delays[i]
        energy = avg_energies[i]
        plt.scatter(delay, energy, s=200, c=[colors[i]],
                    alpha=0.7, edgecolors='black', linewidth=2)
        plt.annotate(name, (delay, energy), fontsize=9,
                     xytext=(5, 5), textcoords='offset points')
    plt.xlabel('平均时延 (秒)')
    plt.ylabel('平均功耗 (焦耳)')
    plt.title('时延-功耗权衡', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # 6. 综合性能雷达图
    plt.subplot(2, 3, 6, projection='polar')

    # 归一化指标(越小越好的指标要反转)
    metrics = {
        '奖励': avg_rewards,
        '时延': [1 / d if d > 0 else 0 for d in avg_delays],  # 反转
        '功耗': [1 / e if e > 0 else 0 for e in avg_energies],  # 反转
    }

    # 归一化到0-1
    normalized_metrics = {}
    for key, values in metrics.items():
        max_val = max(values) if max(values) > 0 else 1
        normalized_metrics[key] = [v / max_val for v in values]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    # 只绘制前5个算法(避免过于拥挤)
    for i, name in enumerate(algorithm_names[:5]):
        values = [normalized_metrics[key][i] for key in metrics.keys()]
        values += values[:1]  # 闭合
        plt.plot(angles, values, 'o-', linewidth=2,
                 label=name, color=colors[i])
        plt.fill(angles, values, alpha=0.15, color=colors[i])

    plt.xticks(angles[:-1], list(metrics.keys()))
    plt.ylim(0, 1)
    plt.title('综合性能对比(归一化)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig('algorithm_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✅ 算法对比图表已保存到 algorithm_comparison.png")
    plt.show()

    # 打印详细对比表格
    print_comparison_table(all_results, algorithm_names)


def print_comparison_table(all_results, algorithm_names):
    """打印符合 IEEE 论文规范的算法对比表格 (Mean ± Std)"""
    print("\n" + "=" * 115)
    print("Table: Statistical Validation on Benchmark Workloads (Mean ± Std over episodes)")
    print("=" * 115)
    print(
        f"{'Algorithm':<18} | {'Avg Reward':<18} | {'Latency (s)':<18} | {'Energy (J)':<18} | {'SLA Violation (%)':<18}")
    print("-" * 115)

    for name in algorithm_names:
        results = all_results[name]

        # 计算均值 (Mean)
        avg_reward = np.mean(results['episode_rewards'])
        avg_delay = np.mean(results['avg_wait_times'])  # 注意你字典里存的是 avg_wait_times
        avg_energy = np.mean(results['total_energy'])
        avg_sla = np.mean(results['sla_violation_rate']) if 'sla_violation_rate' in results else 0.0

        # 计算标准差 (Std)
        std_reward = np.std(results['episode_rewards'])
        std_delay = np.std(results['avg_wait_times'])
        std_energy = np.std(results['total_energy'])
        std_sla = np.std(results['sla_violation_rate']) if 'sla_violation_rate' in results else 0.0

        # 格式化输出: Mean ± Std
        str_reward = f"{avg_reward:.1f} ± {std_reward:.1f}"
        str_delay = f"{avg_delay:.2f} ± {std_delay:.2f}"
        str_energy = f"{avg_energy:.1f} ± {std_energy:.1f}"
        str_sla = f"{avg_sla:.1f} ± {std_sla:.1f}"

        print(f"{name:<18} | {str_reward:<18} | {str_delay:<18} | {str_energy:<18} | {str_sla:<18}")

    print("=" * 115 + "\n")


# ============ 评估函数(增强版:记录功耗) ============
def evaluate_agent(model_path, num_boards=3, num_servers=1, episodes=10,
                   visualize=True, time_step=1.0, wireless_ratio=0.5):
    """
    评估智能体性能

    参数:
    model_path: 模型路径
    num_boards: 开发板数量
    num_servers: 服务器数量
    episodes: 评估轮数
    visualize: 是否可视化
    time_step: 时间步长
    wireless_ratio: 无线连接比例
    """
    env = TaskSchedulingEnv(num_boards=num_boards, num_servers=num_servers,
                            time_step=time_step, wireless_ratio=wireless_ratio)

    device_names = [d.name for d in env.devices]
    agent = DDQNAgent(env.state_dim, env.action_dim, device_names=device_names)
    agent.load(model_path)
    agent.epsilon = 0.0

    results = {
        'episode_rewards': [],
        'avg_wait_times': [],
        'completed_tasks': [],
        'task_completions': [],
        'device_usage': [],
        'total_energy': [],  # ✅ 新增
        'transmission_energy': [],  # ✅ 新增
        'computation_energy': [],  # ✅ 新增
        'channel_states': []  # ✅ 新增
    }

    print(f"\n{'=' * 60}")
    print(f"开始评估模型: {model_path}")
    print(f"设备配置: {num_servers}个服务器 + {num_boards}个开发板")
    print(f"无线连接比例: {wireless_ratio * 100:.0f}%")
    print(f"{'=' * 60}\n")

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        task_completions = []
        device_usage = {i: 0 for i in range(env.action_dim)}
        episode_energy = 0.0
        episode_trans_energy = 0.0
        episode_comp_energy = 0.0
        channel_stats = {'wired': 0, 'good': 0, 'medium': 0, 'bad': 0}

        for step in range(1000):
            action = agent.get_action(state, training=False)
            device_usage[action] += 1

            next_state, reward, done, info = env.step(action)
            state = next_state
            total_reward += reward

            if 'task' in info and info['task'] is not None:
                task_completions.append({
                    'step': step,
                    'task': info['task'],
                    'device': info['device'],
                    'wait_time': info['wait_time'],
                    'transmission_time': info.get('transmission_time', 0),
                    'execution_time': info['execution_time'],
                    'total_energy': info.get('total_energy', 0),
                    'channel_state': info.get('channel_state', 'unknown')
                })

                # ✅ 累计功耗
                episode_energy += info.get('total_energy', 0)
                episode_trans_energy += info.get('transmission_energy', 0)
                episode_comp_energy += info.get('computation_energy', 0)

                # ✅ 统计信道状态
                ch_state = info.get('channel_state', 'unknown')
                if ch_state in channel_stats:
                    channel_stats[ch_state] += 1

            if visualize and step % 100 == 0:
                env.render()

            if done:
                break

        results['episode_rewards'].append(total_reward)

        if env.total_tasks > 0:
            avg_wait_time = env.total_wait_time / env.total_tasks
            results['avg_wait_times'].append(avg_wait_time)
        else:
            results['avg_wait_times'].append(0)

        results['completed_tasks'].append(len(env.completed_tasks))
        results['task_completions'].append(task_completions)
        results['device_usage'].append(device_usage)
        results['total_energy'].append(episode_energy)
        results['transmission_energy'].append(episode_trans_energy)
        results['computation_energy'].append(episode_comp_energy)
        results['channel_states'].append(channel_stats)

        device_str = " | ".join([f"{device_names[i]}: {device_usage[i]}"
                                 for i in range(env.action_dim)])

        print(f"Episode {episode}/{episodes} | "
              f"Reward: {total_reward:.2f} | "
              f"AvgWait: {results['avg_wait_times'][-1]:.2f}s | "
              f"Energy: {episode_energy:.1f}J | "
              f"Completed: {len(env.completed_tasks)}")
        print(f"             设备使用: {device_str}")
        print(f"             功耗分解: 传输={episode_trans_energy:.1f}J, "
              f"计算={episode_comp_energy:.1f}J\n")

    # 打印总结
    print(f"\n{'=' * 60}")
    print(f"评估完成!")
    print(f"平均奖励: {np.mean(results['episode_rewards']):.2f}")
    print(f"平均等待时间: {np.mean(results['avg_wait_times']):.2f}s")
    print(f"平均完成任务数: {np.mean(results['completed_tasks']):.1f}")
    print(f"平均总功耗: {np.mean(results['total_energy']):.1f}J")
    print(f"  - 传输功耗: {np.mean(results['transmission_energy']):.1f}J")
    print(f"  - 计算功耗: {np.mean(results['computation_energy']):.1f}J")

    total_usage = {i: 0 for i in range(env.action_dim)}
    for usage in results['device_usage']:
        for i in range(env.action_dim):
            total_usage[i] += usage[i]

    print(f"\n设备使用分布:")
    total_tasks = sum(total_usage.values())
    for i in range(env.action_dim):
        percentage = (total_usage[i] / total_tasks * 100) if total_tasks > 0 else 0
        print(f"  {device_names[i]}: {total_usage[i]} 次 ({percentage:.1f}%)")

    # ✅ 打印信道状态统计
    print(f"\n信道状态分布:")
    total_channel_stats = {'wired': 0, 'good': 0, 'medium': 0, 'bad': 0}
    for stats in results['channel_states']:
        for k, v in stats.items():
            total_channel_stats[k] += v

    total_obs = sum(total_channel_stats.values())
    for state, count in total_channel_stats.items():
        if count > 0:
            percentage = (count / total_obs * 100) if total_obs > 0 else 0
            print(f"  {state}: {count} 次 ({percentage:.1f}%)")

    print(f"{'=' * 60}\n")

    return results


# ============ 可视化函数(增强版:包含功耗和信道) ============
def plot_training_history(history, num_devices):
    """可视化训练历史"""
    fig = plt.figure(figsize=(20, 15))

    device_names = ["服务器"] + [f"开发板{i}" for i in range(1, num_devices)]
    colors = plt.cm.tab10(np.linspace(0, 1, num_devices))

    # 1. 奖励曲线
    plt.subplot(3, 3, 1)
    plt.plot(history['episode_rewards'], alpha=0.6, linewidth=0.5)
    plt.title('Episode Rewards', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True, alpha=0.3)

    # 2. 平滑奖励
    plt.subplot(3, 3, 2)
    window_size = 50
    smoothed_rewards = pd.Series(history['episode_rewards']).rolling(window=window_size).mean()
    plt.plot(smoothed_rewards, linewidth=2, color='blue')
    plt.title(f'Smoothed Rewards (window={window_size})', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Smoothed Reward')
    plt.grid(True, alpha=0.3)

    # 3. 平均等待时间
    plt.subplot(3, 3, 3)
    plt.plot(history['avg_wait_times'], alpha=0.6, linewidth=0.5, color='orange')
    smoothed_wait = pd.Series(history['avg_wait_times']).rolling(window=window_size).mean()
    plt.plot(smoothed_wait, linewidth=2, color='red')
    plt.title('Average Wait Time', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Wait Time (s)')
    plt.legend(['Raw', f'Smoothed (window={window_size})'])
    plt.grid(True, alpha=0.3)

    # 4. 损失曲线
    plt.subplot(3, 3, 4)
    plt.plot(history['losses'], alpha=0.6, linewidth=0.5, color='green')
    smoothed_loss = pd.Series(history['losses']).rolling(window=window_size).mean()
    plt.plot(smoothed_loss, linewidth=2, color='darkgreen')
    plt.title('Training Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.legend(['Raw', f'Smoothed (window={window_size})'])
    plt.grid(True, alpha=0.3)

    # ✅ 5. 总功耗趋势
    plt.subplot(3, 3, 5)
    plt.plot(history['total_energy'], alpha=0.6, linewidth=0.5, color='purple')
    smoothed_energy = pd.Series(history['total_energy']).rolling(window=window_size).mean()
    plt.plot(smoothed_energy, linewidth=2, color='darkviolet')
    plt.title('Total Energy Consumption', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Energy (J)')
    plt.legend(['Raw', f'Smoothed (window={window_size})'])
    plt.grid(True, alpha=0.3)

    # 6. 设备使用分布
    plt.subplot(3, 3, 6)
    recent_usage = history['device_usage'][-100:] if len(history['device_usage']) >= 100 else history['device_usage']
    total_usage = {i: 0 for i in range(num_devices)}

    for usage in recent_usage:
        for i in range(num_devices):
            if i in usage:
                total_usage[i] += usage[i]

    usage_values = [total_usage[i] for i in range(num_devices)]

    plt.bar(device_names, usage_values, color=colors)
    plt.title('设备使用分布 (最后100轮)', fontsize=14, fontweight='bold')
    plt.ylabel('任务数量')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(usage_values):
        if v > 0:
            plt.text(i, v + max(usage_values) * 0.02, str(v), ha='center', va='bottom', fontweight='bold')

    # ✅ 7. 信道状态分布
    plt.subplot(3, 3, 7)
    if history['channel_states']:
        channel_totals = {'wired': 0, 'good': 0, 'medium': 0, 'bad': 0}
        for stats in history['channel_states'][-100:]:
            for k, v in stats.items():
                channel_totals[k] += v

        # 过滤非零值
        filtered_channels = {k: v for k, v in channel_totals.items() if v > 0}

        if filtered_channels:
            labels = list(filtered_channels.keys())
            values = list(filtered_channels.values())
            channel_colors = {'wired': 'green', 'good': 'lightgreen',
                              'medium': 'yellow', 'bad': 'red'}
            pie_colors = [channel_colors.get(l, 'gray') for l in labels]

            plt.pie(values, labels=labels, autopct='%1.1f%%', colors=pie_colors, startangle=90)
        plt.title('信道状态分布 (最后100轮)', fontsize=14, fontweight='bold')

    # 8. 时延-功耗权衡
    plt.subplot(3, 3, 8)
    if len(history['avg_delay']) > 0 and len(history['total_energy']) > 0:
        # 归一化
        delays = np.array(history['avg_delay'])
        energies = np.array(history['total_energy'])

        # 平滑
        smoothed_delays = pd.Series(delays).rolling(window=window_size).mean()
        smoothed_energies = pd.Series(energies).rolling(window=window_size).mean()

        ax1 = plt.gca()
        ax2 = ax1.twinx()

        ax1.plot(smoothed_delays, linewidth=2, color='blue', label='时延')
        ax2.plot(smoothed_energies, linewidth=2, color='red', label='功耗')

        ax1.set_xlabel('Episode')
        ax1.set_ylabel('平均时延 (s)', color='blue')
        ax2.set_ylabel('总功耗 (J)', color='red')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax2.tick_params(axis='y', labelcolor='red')

        plt.title('时延-功耗权衡', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)

    # 9. 设备使用趋势
    plt.subplot(3, 3, 9)
    window = 50
    device_trends = {i: [] for i in range(num_devices)}

    for start in range(0, len(history['device_usage']), window):
        end = min(start + window, len(history['device_usage']))
        window_usage = history['device_usage'][start:end]

        usage_sum = {i: 0 for i in range(num_devices)}
        for usage in window_usage:
            for i in range(num_devices):
                if i in usage:
                    usage_sum[i] += usage[i]

        for i in range(num_devices):
            device_trends[i].append(usage_sum[i])

    x = list(range(len(device_trends[0])))
    for i in range(num_devices):
        plt.plot(x, device_trends[i], marker='o', linewidth=2, label=device_names[i], color=colors[i])

    plt.title(f'设备使用趋势 (每{window}轮)', fontsize=14, fontweight='bold')
    plt.xlabel(f'时间段 (×{window}轮)')
    plt.ylabel('任务数量')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("✅ 训练历史图表已保存到 training_history.png")
    plt.show()


def plot_evaluation_results(results, num_devices):
    """可视化评估结果"""
    fig = plt.figure(figsize=(20, 12))

    device_names = ["服务器"] + [f"开发板{i}" for i in range(1, num_devices)]
    colors = plt.cm.tab10(np.linspace(0, 1, num_devices))

    # 1. 奖励
    plt.subplot(2, 4, 1)
    episodes = list(range(1, len(results['episode_rewards']) + 1))
    plt.bar(episodes, results['episode_rewards'], color='steelblue')
    plt.title('评估奖励', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True, alpha=0.3, axis='y')

    # 2. 平均等待时间
    plt.subplot(2, 4, 2)
    plt.bar(episodes, results['avg_wait_times'], color='coral')
    plt.title('平均等待时间', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Wait Time (s)')
    plt.grid(True, alpha=0.3, axis='y')

    # 3. 完成任务数
    plt.subplot(2, 4, 3)
    plt.bar(episodes, results['completed_tasks'], color='lightgreen')
    plt.title('完成任务数', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Number of Tasks')
    plt.grid(True, alpha=0.3, axis='y')

    # 4. 总功耗
    plt.subplot(2, 4, 4)
    plt.bar(episodes, results['total_energy'], color='purple')
    plt.title('总功耗', fontsize=14, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Energy (J)')
    plt.grid(True, alpha=0.3, axis='y')

    # 5. 设备使用分布
    plt.subplot(2, 4, 5)
    total_usage = {i: 0 for i in range(num_devices)}
    for usage in results['device_usage']:
        for i in range(num_devices):
            if i in usage:
                total_usage[i] += usage[i]

    usage_values = [total_usage[i] for i in range(num_devices)]

    non_zero_devices = [(device_names[i], usage_values[i], colors[i])
                        for i in range(num_devices) if usage_values[i] > 0]

    if non_zero_devices:
        labels, values, pie_colors = zip(*non_zero_devices)
        plt.pie(values, labels=labels, autopct='%1.1f%%',
                colors=pie_colors, startangle=90)
    plt.title('设备使用分布', fontsize=14, fontweight='bold')

    # 6. 任务完成时间分布
    plt.subplot(2, 4, 6)
    all_wait_times = []
    for completions in results['task_completions']:
        for task_info in completions:
            all_wait_times.append(task_info['wait_time'])

    if all_wait_times:
        plt.hist(all_wait_times, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        plt.title('任务等待时间分布', fontsize=14, fontweight='bold')
        plt.xlabel('等待时间 (s)')
        plt.ylabel('任务数量')
        plt.axvline(np.mean(all_wait_times), color='red', linestyle='--',
                    linewidth=2, label=f'平均={np.mean(all_wait_times):.2f}s')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')

    # 7. 功耗分解对比
    plt.subplot(2, 4, 7)
    avg_trans_energy = np.mean(results['transmission_energy'])
    avg_comp_energy = np.mean(results['computation_energy'])

    categories = ['传输功耗', '计算功耗']
    values = [avg_trans_energy, avg_comp_energy]
    bar_colors = ['orange', 'green']

    bars = plt.bar(categories, values, color=bar_colors, alpha=0.7)
    plt.title('平均功耗分解', fontsize=14, fontweight='bold')
    plt.ylabel('能量 (J)')
    plt.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.1f}J', ha='center', va='bottom', fontweight='bold')

    # 8. 信道状态对时延的影响
    plt.subplot(2, 4, 8)
    channel_delays = {'wired': [], 'good': [], 'medium': [], 'bad': []}

    for completions in results['task_completions']:
        for task_info in completions:
            ch_state = task_info.get('channel_state', 'unknown')
            if ch_state in channel_delays:
                channel_delays[ch_state].append(task_info['wait_time'])

    # 计算每种信道状态的平均时延
    channel_avg_delays = {}
    for state, delays in channel_delays.items():
        if delays:
            channel_avg_delays[state] = np.mean(delays)

    if channel_avg_delays:
        states = list(channel_avg_delays.keys())
        avg_delays = list(channel_avg_delays.values())
        state_colors = {'wired': 'green', 'good': 'lightgreen',
                        'medium': 'yellow', 'bad': 'red'}
        bar_colors = [state_colors.get(s, 'gray') for s in states]

        bars = plt.bar(states, avg_delays, color=bar_colors, alpha=0.7, edgecolor='black')
        plt.title('信道状态对平均时延的影响', fontsize=14, fontweight='bold')
        plt.ylabel('平均等待时间 (s)')
        plt.grid(True, alpha=0.3, axis='y')

        for bar, val in zip(bars, avg_delays):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{val:.2f}s', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('evaluation_results.png', dpi=150, bbox_inches='tight')
    print("✅ 评估结果图表已保存到 evaluation_results.png")
    plt.show()


def run_priority_analysis_experiment():
    """
    [终极版] 分优先级任务调度性能分析 (低、中、高三负载全维度对比)
    强制对齐任务数，保证绝对公平的控制变量测试
    """
    print("\n" + "=" * 80)
    print("🚀 启动实验: 分优先级任务性能分析 (Low/Med/High 三负载全景测试)")
    print("=" * 80)

    num_boards = 7
    load_profiles = [
        {"name": "LowLoad", "rate": (0, 0.5), "title": "低负载 (LowLoad)"},
        {"name": "MedLoad", "rate": (0, 1.0), "title": "中负载 (MedLoad)"},
        {"name": "HighLoad", "rate": (0, 1.5), "title": "高负载 (HighLoad)"}
    ]

    algos = [
        {'name': 'SLA-DDQN (本文)', 'type': 'ddqn', 'mask': True, 'model_name': 'SLA-DDQN'},
        {'name': 'Standard-DDQN', 'type': 'ddqn', 'mask': False, 'model_name': 'Standard-DDQN'},
        {'name': 'Standard-DQN', 'type': 'dqn', 'mask': False, 'model_name': 'Standard-DQN'},
        {'name': 'Greedy-Load', 'type': 'baseline', 'mask': False, 'model_name': None}
    ]

    # 存储所有结果的大字典
    all_results_sla = {lp['name']: {algo['name']: [] for algo in algos} for lp in load_profiles}
    all_results_wait = {lp['name']: {algo['name']: [] for algo in algos} for lp in load_profiles}
    priorities = [1, 2, 3, 4, 5]

    for profile in load_profiles:
        load_name = profile['name']
        print(f"\n{'=' * 60}")
        print(f"🔥 正在测试场景: {profile['title']}")
        print(f"{'=' * 60}")

        config = ExperimentConfig(
            num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
            max_steps=500, time_step=5.0,
            task_arrival_rate=profile['rate'],
            channel_fluctuation='normal'
        )
        env = TaskSchedulingEnv(config=config)
        device_names = [d.name for d in env.devices]

        priority_stats = {algo['name']: {p: {'total': 0, 'violations': 0, 'wait_times': []} for p in range(1, 6)} for
                          algo in algos}

        for algo in algos:
            print(f">> 正在评估: {algo['name']} ...")

            if algo['type'] == 'baseline':
                agent = LoadBalancingScheduler(env.action_dim)
            else:
                model_path = f"saved_models/exp3_scale_{num_boards}_{algo['model_name']}_{load_name}_final.pt"
                if not os.path.exists(model_path):
                    model_path = f"saved_models/paper_exp_{algo['model_name'].replace(' ', '_')}_final.pt"

                if not os.path.exists(model_path):
                    print(f"  ❌ 警告: 找不到模型 {model_path}")
                    continue

                if algo['type'] == 'ddqn':
                    agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
                else:
                    agent = DQNAgent(env.state_dim, env.action_dim, device_names, dueling=False)

                agent.load(model_path)
                env.use_action_mask = algo['mask']

            # 强制重置相同的随机种子，确保每个算法面临的任务流 100% 相同！
            np.random.seed(2027)
            random.seed(2027)
            torch.manual_seed(2027)

            for ep in range(20):
                state = env.reset()
                for step in range(env.max_steps):
                    if algo['type'] != 'baseline':
                        mask = env.get_action_mask()
                        action = agent.get_action(state, training=False, action_mask=mask)
                    else:
                        action = agent.select_action(state, env)

                    next_state, reward, done, info = env.step(action)
                    state = next_state

                    if info.get('allocated', False):
                        task = info['task']
                        prio = task.priority
                        priority_stats[algo['name']][prio]['total'] += 1
                        priority_stats[algo['name']][prio]['wait_times'].append(info['wait_time'])
                        if info.get('delay_norm', 0) > 1.0:
                            priority_stats[algo['name']][prio]['violations'] += 1
                    if done: break

        # 整理该负载下的数据并打印
        print(f"\n📊 【{profile['title']}】 统计结果:")
        for algo in algos:
            for p in priorities:
                stats = priority_stats[algo['name']][p]
                total = stats['total']
                vio_rate = (stats['violations'] / total * 100) if total > 0 else 0
                avg_wait = np.mean(stats['wait_times']) if total > 0 else 0

                all_results_sla[load_name][algo['name']].append(vio_rate)
                all_results_wait[load_name][algo['name']].append(avg_wait)

            # 打印一行便于复制的格式
            sla_str = " | ".join([f"P{p}:{all_results_sla[load_name][algo['name']][p - 1]:5.1f}%" for p in priorities])
            print(f"  {algo['name']:<18} -> 违约率: [ {sla_str} ]")

    # ================= 综合绘图 (3行2列大图) =================
    print("\n🎨 正在生成 3x2 高清对比大图...")
    plt.style.use('default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    x = np.arange(len(priorities))
    width = 0.2
    colors = ['#D62728', '#1F77B4', '#7F7F7F', '#2CA02C']

    for row, profile in enumerate(load_profiles):
        load_name = profile['name']

        # 左列: SLA违约率
        ax1 = axes[row, 0]
        for i, algo in enumerate(algos):
            offset = (i - 1.5) * width
            ax1.bar(x + offset, all_results_sla[load_name][algo['name']], width, label=algo['name'], color=colors[i],
                    edgecolor='black')

        ax1.set_ylabel('SLA违约率 (%)', fontsize=12, fontweight='bold')
        if row == 2: ax1.set_xlabel('任务优先级', fontsize=12, fontweight='bold')
        ax1.set_title(f'{profile["title"]} - SLA 违约率', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"P{p}" for p in priorities], fontsize=11)
        ax1.grid(True, axis='y', linestyle='--', alpha=0.5)
        if row == 0: ax1.legend(loc='upper right', fontsize=10)

        # 右列: 平均等待时间
        ax2 = axes[row, 1]
        for i, algo in enumerate(algos):
            offset = (i - 1.5) * width
            ax2.bar(x + offset, all_results_wait[load_name][algo['name']], width, label=algo['name'], color=colors[i],
                    edgecolor='black')

        ax2.set_ylabel('平均等待时间 (s)', fontsize=12, fontweight='bold')
        if row == 2: ax2.set_xlabel('任务优先级', fontsize=12, fontweight='bold')
        ax2.set_title(f'{profile["title"]} - 任务等待时间', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"P{p}" for p in priorities], fontsize=11)
        ax2.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('paper_fig_priority_all_loads.png', dpi=300)
    print("\n✅ 终极实验完成！图片已保存为 paper_fig_priority_all_loads.png")

def run_channel_sensitivity_with_variance(eval_episodes=20):
    """
    [专门针对审稿人 Comment 5 - Table 9/10/11 补方差]
    复用已训练好的模型(SLA-DDQN / Standard-DDQN / Standard-DQN / Greedy-Load)，
    不需要重新训练，只是对每个 (负载, 信道波动模式) 组合多跑 eval_episodes 次评估，
    从 evaluate_algorithm() 已经返回的逐 episode 列表里算出 mean ± std，
    取代原 Table 9/10/11 里裸的单一百分比数字。

    负载级别 (与 Table 3 一致): LowLoad=(0,0.5) / MedLoad=(0,1.0) / HighLoad=(0,1.5)
    信道模式 (与论文 Table 9-11 列名一致):
        slow   -> Quasi-Static
        normal -> Routine Fluctuation
        fast   -> High-Frequency Jitter
    """
    print("\n" + "=" * 80)
    print("🌊 启动信道敏感性实验 (补充方差版，全部负载级别)")
    print("=" * 80)

    num_boards = 7

    load_profiles = [
        {"name": "LowLoad",  "rate": (0, 0.5), "label": "Low Load"},
        {"name": "MedLoad",  "rate": (0, 1.0), "label": "Medium Load"},
        {"name": "HighLoad", "rate": (0, 1.5), "label": "High Load"},
    ]

    channel_modes = [
        {'mode': 'slow',   'label': 'Quasi-Static'},
        {'mode': 'normal', 'label': 'Routine Fluctuation'},
        {'mode': 'fast',   'label': 'High-Frequency Jitter'},
    ]

    algos = [
        {'name': 'SLA-DDQN',      'type': 'ddqn', 'mask': True},
        {'name': 'Standard-DDQN', 'type': 'ddqn', 'mask': False},
        {'name': 'Standard-DQN',  'type': 'dqn',  'mask': False},
        {'name': 'Greedy-Load',   'type': 'baseline', 'mask': False},
    ]

    # results[load_name][mode][algo_name] = {'mean':.., 'std':.., 'n':..}
    results = {}

    for profile in load_profiles:
        load_name = profile['name']
        results[load_name] = {}
        print(f"\n{'='*80}\n📊 负载级别: {profile['label']} (rate={profile['rate']})\n{'='*80}")

        for mode_info in channel_modes:
            f_mode = mode_info['mode']
            print(f"\n  🌊 信道模式: {mode_info['label']} ({f_mode})")

            config = ExperimentConfig(
                num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
                max_steps=500, time_step=5.0,
                task_arrival_rate=profile['rate'],
                channel_fluctuation=f_mode
            )
            env = TaskSchedulingEnv(config=config)
            device_names = [d.name for d in env.devices]

            results[load_name][f_mode] = {}

            for algo in algos:
                if algo['type'] == 'baseline':
                    agent = LoadBalancingScheduler(env.action_dim)
                    res = evaluate_algorithm(agent, env, episodes=eval_episodes, algorithm_type='baseline')
                else:
                    # 复用已训练好的模型，路径规则与 run_channel_sensitivity_experiment 保持一致
                    model_path = f"saved_models/exp3_scale_{num_boards}_{algo['name']}_{load_name}_final.pt"
                    if not os.path.exists(model_path):
                        model_path = f"saved_models/paper_exp_{algo['name'].replace(' ', '_')}_final.pt"

                    if not os.path.exists(model_path):
                        print(f"    ❌ 找不到模型: {algo['name']}，请检查路径 {model_path}")
                        results[load_name][f_mode][algo['name']] = {'mean': None, 'std': None, 'n': 0}
                        continue

                    if algo['type'] == 'ddqn':
                        agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
                    else:
                        agent = DQNAgent(env.state_dim, env.action_dim, device_names, dueling=False)
                    agent.load(model_path)
                    env.use_action_mask = algo['mask']
                    res = evaluate_algorithm(agent, env, episodes=eval_episodes, algorithm_type='rl')

                vio = np.asarray(res['sla_violation_rate'], dtype=float)
                results[load_name][f_mode][algo['name']] = {
                    'mean': float(np.mean(vio)), 'std': float(np.std(vio)), 'n': len(vio)
                }
                print(f"    -> {algo['name']:<16}: {np.mean(vio):.2f} ± {np.std(vio):.2f} % (n={len(vio)})")

    # 保存
    with open('channel_sensitivity_variance_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n✅ 结果已保存到 channel_sensitivity_variance_results.pkl")

    # 导出三张 markdown 表格，格式对齐 Table 9/10/11
    for profile in load_profiles:
        load_name = profile['name']
        lines = [
            f"### Table: Impact of channel fluctuation on task violation rate under {profile['label']} (%)",
            "",
            "| Algorithm | Quasi-Static | Routine Fluctuation | High-Frequency Jitter |",
            "|---|---|---|---|",
        ]
        for algo in algos:
            name = algo['name']
            row = [name]
            for mode_info in channel_modes:
                m = results[load_name][mode_info['mode']][name]
                if m['mean'] is None:
                    row.append("N/A")
                else:
                    row.append(f"{m['mean']:.2f} ± {m['std']:.2f}")
            lines.append("| " + " | ".join(row) + " |")

        fname = f"table_channel_sensitivity_{load_name}.md"
        with open(fname, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        print(f"\n" + "\n".join(lines))
        print(f"✅ 已导出: {fname}")

    return results


def run_channel_sensitivity_experiment():
    """
    [修改版] 信道波动频率敏感性分析 (高负载 + 增加 Standard-DDQN)
    """
    print("\n" + "=" * 80)
    print("🚀 启动实验: 信道波动频率鲁棒性分析 (HighLoad 高负载测试)")
    print("=" * 80)

    # 固定使用 7板场景 (高负载) 作为测试基准
    num_boards = 7
    load_name = "MedLoad"  # ✅ 修改为高负载

    modes = [
        {'mode': 'slow', 'label': '准静态 (慢衰落)'},
        {'mode': 'normal', 'label': '常规波动 (原设定)'},
        {'mode': 'fast', 'label': '高频抖动 (快衰落)'}
    ]

    # ✅ 加入了 Standard-DDQN，共计 4 个对比算法
    algos = [
        {'name': 'SLA-DDQN', 'type': 'ddqn', 'mask': True},
        {'name': 'Standard-DDQN', 'type': 'ddqn', 'mask': False},  # 新增
        {'name': 'Standard-DQN', 'type': 'dqn', 'mask': False},
        {'name': 'Greedy-Load', 'type': 'baseline', 'mask': False}
    ]

    results_sla = {algo['name']: [] for algo in algos}
    results_reward = {algo['name']: [] for algo in algos}

    for mode_info in modes:
        f_mode = mode_info['mode']
        print(f"\n🌊 正在测试信道环境: {mode_info['label']}")

        # ✅ 构建高负载信道环境配置
        config = ExperimentConfig(
            num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
            max_steps=500, time_step=5.0,
            task_arrival_rate=(0, 1),  # ✅ 高负载的任务到达率
            channel_fluctuation=f_mode  # 传入波动模式
        )
        env = TaskSchedulingEnv(config=config)
        device_names = [d.name for d in env.devices]

        for algo in algos:
            if algo['type'] == 'baseline':
                agent = LoadBalancingScheduler(env.action_dim)
                res = evaluate_algorithm(agent, env, episodes=15, algorithm_type='baseline')
            else:
                model_path = f"saved_models/exp3_scale_{num_boards}_{algo['name']}_{load_name}_final.pt"
                # fallback 查找
                if not os.path.exists(model_path):
                    model_path = f"saved_models/paper_exp_{algo['name'].replace(' ', '_')}_final.pt"

                if not os.path.exists(model_path):
                    print(f"  ❌ 警告: 找不到模型 {model_path}，该项记录为0")
                    res = {'sla_violation_rate': [0], 'episode_rewards': [0]}
                else:
                    print(f"  ✅ 加载模型: {model_path}")
                    if algo['type'] == 'ddqn':
                        agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
                    else:
                        agent = DQNAgent(env.state_dim, env.action_dim, device_names, dueling=False)
                    agent.load(model_path)
                    env.use_action_mask = algo['mask']
                    res = evaluate_algorithm(agent, env, episodes=15, algorithm_type='rl')

            avg_sla = np.mean(res['sla_violation_rate'])
            avg_reward = np.mean(res['episode_rewards'])

            results_sla[algo['name']].append(avg_sla)
            results_reward[algo['name']].append(avg_reward)

            print(f"     -> {algo['name']}: SLA违约率 {avg_sla:.1f}%, 平均奖励 {avg_reward:.1f}")

    # ================= 绘图部分 =================
    print("\n🎨 正在生成信道鲁棒性对比图 (4算法版)...")
    plt.style.use('default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # 稍微加宽一点
    x_labels = [m['label'] for m in modes]
    x = np.arange(len(x_labels))

    # ✅ 为 4 个算法重新分配柱子宽度和位置
    width = 0.2
    # 本文SLA-DDQN(红), Standard-DDQN(蓝), Standard-DQN(灰), 贪婪(绿)
    colors = ['#D62728', '#1F77B4', '#7F7F7F', '#2CA02C']

    # 子图1: SLA 违约率
    ax1 = axes[0]
    for i, algo in enumerate(algos):
        offset = (i - 1.5) * width  # 核心：计算 4 个柱子的中心偏移
        ax1.bar(x + offset, results_sla[algo['name']], width, label=algo['name'], color=colors[i], edgecolor='black')

    ax1.set_ylabel('平均SLA违约率 (%)', fontsize=12, fontweight='bold')
    ax1.set_title('信道波动频率对 SLA 违约率的影响 (高负载)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=11)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax1.legend()

    # 子图2: 奖励
    ax2 = axes[1]
    for i, algo in enumerate(algos):
        offset = (i - 1.5) * width
        ax2.bar(x + offset, results_reward[algo['name']], width, label=algo['name'], color=colors[i], edgecolor='black')

    ax2.set_ylabel('平均累积奖励', fontsize=12, fontweight='bold')
    ax2.set_title('信道波动频率对奖励的影响 (高负载)', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=11)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('paper_fig_channel_robustness_highload.png', dpi=300)


def run_complexity_overhead_experiment():
    """
    [终极版+CPU] 算法实际推理开销与资源占用测试 (基于真实训练权重)
    新增：CPU 占用率监控
    """
    import time
    import psutil
    import os
    import torch
    import numpy as np

    print("\n" + "=" * 105)
    print("🚀 启动实验: 算法实际推理开销与资源占用测试 (包含 CPU 占用率)")
    print("=" * 105)

    board_scales = [3, 5, 7, 10, 13]
    load_preference = ["HighLoad", "MedLoad", "LowLoad"]

    algos = [
        {'name': 'SLA-DDQN', 'type': 'ddqn', 'mask': True},
        {'name': 'Standard-DDQN', 'type': 'ddqn', 'mask': False},
        {'name': 'Standard-DQN', 'type': 'dqn', 'mask': False}
    ]

    print(
        f"{'节点规模':<10} | {'算法名称':<15} | {'掩码耗时(ms)':<12} | {'推理耗时(ms)':<12} | {'总时延(ms)':<10} | {'内存(MB)':<10} | {'CPU占用(%)':<10}")
    print("-" * 105)

    for boards in board_scales:
        total_nodes = boards + 1

        config = ExperimentConfig(num_boards=boards, num_servers=1, wireless_ratio=1.0)
        env = TaskSchedulingEnv(config=config)
        device_names = [d.name for d in env.devices]

        for algo in algos:
            # 1. 寻找真实模型文件
            model_path = None
            for load in load_preference:
                temp_path = f"saved_models/exp3_scale_{boards}_{algo['name']}_{load}_final.pt"
                if os.path.exists(temp_path):
                    model_path = temp_path
                    break

            if not model_path:
                print(f"{total_nodes:<10d} | {algo['name']:<15} | ❌ 找不到对应 .pt 文件，跳过测试")
                continue

            # 2. 初始化与加载
            if algo['type'] == 'ddqn':
                agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
            else:
                agent = DQNAgent(env.state_dim, env.action_dim, device_names, dueling=False)

            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    agent.load(model_path)
            except Exception as e:
                print(f"  [错误] 模型加载失败: {e}")
                continue

            agent.epsilon = 0.0
            env.use_action_mask = algo['mask']
            state = env.reset()

            # ================= 预热模型 =================
            for _ in range(10):
                mask = env.get_action_mask() if algo['mask'] else None
                _ = agent.get_action(state, training=False, action_mask=mask)

            # ================= 实际测量 =================
            mask_times = []
            infer_times = []

            # 获取当前进程对象
            process = psutil.Process(os.getpid())
            # 第一次调用 cpu_percent 仅作为基准点初始化
            process.cpu_percent(interval=None)

            # 跑 1000 次取平均耗时
            for _ in range(1000):
                if algo['mask']:
                    t0 = time.perf_counter()
                    mask = env.get_action_mask()
                    t1 = time.perf_counter()
                    mask_times.append((t1 - t0) * 1000)
                else:
                    mask = None
                    mask_times.append(0.0)

                t2 = time.perf_counter()
                _ = agent.get_action(state, training=False, action_mask=mask)
                t3 = time.perf_counter()
                infer_times.append((t3 - t2) * 1000)

            # 获取这段代码执行期间的平均 CPU 占用率
            cpu_usage = process.cpu_percent(interval=None)

            avg_mask = np.mean(mask_times)
            avg_infer = np.mean(infer_times)
            total_time = avg_mask + avg_infer
            memory_mb = process.memory_info().rss / 1024 / 1024

            print(
                f"{total_nodes:<10d} | {algo['name']:<15} | {avg_mask:<14.3f} | {avg_infer:<14.3f} | {total_time:<12.3f} | {memory_mb:<10.1f} | {cpu_usage:<8.1f}%")

    print("=" * 105)
    print("✅ 测试完毕！注：由于 PyTorch 在 CPU 上推理可能会自动调用多线程，CPU占用率可能大于 100% (代表使用了多个核)。")

def compare_configurations():
    """
    对比不同配置的性能
    - 有线 vs 无线比例
    - 不同设备数量
    - 功耗和时延权衡
    """
    print(f"\n{'=' * 80}")
    print("开始对比实验:不同无线连接比例的影响")
    print(f"{'=' * 80}\n")

    # 配置1: 全有线
    print("配置1: 全有线连接 (wireless_ratio=0.0)")
    config1 = ExperimentConfig(
        num_boards=3,
        num_servers=1,
        episodes=500,
        max_steps=1000,
        wireless_ratio=0.0,
        render_interval=1000,
        save_path='model_wired'
    )
    history1 = train_agent_with_config(config1, save_config=False)

    # 配置2: 50%无线
    print("\n配置2: 50%无线连接 (wireless_ratio=0.5)")
    config2 = ExperimentConfig(
        num_boards=3,
        num_servers=1,
        episodes=500,
        max_steps=1000,
        wireless_ratio=0.5,
        render_interval=1000,
        save_path='model_mixed'
    )
    history2 = train_agent_with_config(config2, save_config=False)

    # 配置3: 全无线
    print("\n配置3: 全无线连接 (wireless_ratio=1.0)")
    config3 = ExperimentConfig(
        num_boards=3,
        num_servers=1,
        episodes=500,
        max_steps=1000,
        wireless_ratio=1.0,
        render_interval=1000,
        save_path='model_wireless'
    )
    history3 = train_agent_with_config(config3, save_config=False)

    # ✅ 对比可视化
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    window_size = 50
    configs = [
        ('全有线', history1, 'blue'),
        ('50%无线', history2, 'orange'),
        ('全无线', history3, 'red')
    ]

    # 1. 奖励对比
    for name, history, color in configs:
        smoothed = pd.Series(history['episode_rewards']).rolling(window=window_size).mean()
        axes[0, 0].plot(smoothed, label=name, color=color, linewidth=2)
    axes[0, 0].set_title('奖励对比', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Smoothed Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 平均时延对比
    for name, history, color in configs:
        smoothed = pd.Series(history['avg_wait_times']).rolling(window=window_size).mean()
        axes[0, 1].plot(smoothed, label=name, color=color, linewidth=2)
    axes[0, 1].set_title('平均时延对比', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Smoothed Wait Time (s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 功耗对比
    for name, history, color in configs:
        smoothed = pd.Series(history['total_energy']).rolling(window=window_size).mean()
        axes[0, 2].plot(smoothed, label=name, color=color, linewidth=2)
    axes[0, 2].set_title('总功耗对比', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Episode')
    axes[0, 2].set_ylabel('Smoothed Energy (J)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 4. 最终性能对比(奖励)
    final_rewards = [np.mean(h['episode_rewards'][-100:]) for _, h, _ in configs]
    names = [n for n, _, _ in configs]
    colors_bar = [c for _, _, c in configs]
    axes[1, 0].bar(names, final_rewards, color=colors_bar, alpha=0.7)
    axes[1, 0].set_title('最终平均奖励 (最后100轮)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Average Reward')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(final_rewards):
        axes[1, 0].text(i, v + max(final_rewards) * 0.02, f'{v:.1f}',
                        ha='center', va='bottom', fontweight='bold')

    # 5. 最终性能对比(时延)
    final_delays = [np.mean(h['avg_wait_times'][-100:]) for _, h, _ in configs]
    axes[1, 1].bar(names, final_delays, color=colors_bar, alpha=0.7)
    axes[1, 1].set_title('最终平均时延 (最后100轮)', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Average Wait Time (s)')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(final_delays):
        axes[1, 1].text(i, v + max(final_delays) * 0.02, f'{v:.2f}s',
                        ha='center', va='bottom', fontweight='bold')

    # 6. 最终性能对比(功耗)
    final_energies = [np.mean(h['total_energy'][-100:]) for _, h, _ in configs]
    axes[1, 2].bar(names, final_energies, color=colors_bar, alpha=0.7)
    axes[1, 2].set_title('最终平均功耗 (最后100轮)', fontsize=14, fontweight='bold')
    axes[1, 2].set_ylabel('Average Energy (J)')
    axes[1, 2].grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(final_energies):
        axes[1, 2].text(i, v + max(final_energies) * 0.02, f'{v:.1f}J',
                        ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('configuration_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✅ 配置对比图表已保存到 configuration_comparison.png")
    plt.show()

    # 打印总结
    print(f"\n{'=' * 80}")
    print("对比实验总结:")
    print(f"{'=' * 80}")
    for name, history, _ in configs:
        avg_reward = np.mean(history['episode_rewards'][-100:])
        avg_delay = np.mean(history['avg_wait_times'][-100:])
        avg_energy = np.mean(history['total_energy'][-100:])
        print(f"\n{name}:")
        print(f"  平均奖励: {avg_reward:.2f}")
        print(f"  平均时延: {avg_delay:.2f}s")
        print(f"  平均功耗: {avg_energy:.1f}J")
    print(f"{'=' * 80}\n")


def get_custom_config():
    """
    交互式自定义配置

    返回:
    config: ExperimentConfig对象
    """
    print("\n" + "=" * 80)
    print("自定义实验配置")
    print("=" * 80)

    print("\n📦 设备配置:")
    num_servers = int(input("  服务器数量 (默认1): ").strip() or "1")
    num_boards = int(input("  开发板数量 (默认3): ").strip() or "3")
    wireless_ratio = float(input("  无线连接比例 0-1 (默认0.5): ").strip() or "0.5")

    print("\n⚙️ 训练参数:")
    episodes = int(input("  训练轮数 (默认2000): ").strip() or "2000")
    max_steps = int(input("  每轮最大步数 (默认1000): ").strip() or "1000")
    time_step = float(input("  时间步长(秒) (默认1.0): ").strip() or "1.0")

    print("\n📋 任务生成:")
    initial_task_count = int(input("  初始任务数 (默认5): ").strip() or "5")
    arrival_min = int(input("  任务到达率-最小值 (默认0): ").strip() or "0")
    arrival_max = int(input("  任务到达率-最大值 (默认2): ").strip() or "2")
    task_allocation_interval = int(input("  任务分配间隔(每N步分配一个任务) (默认1): ").strip() or "1")

    print("\n🎯 奖励函数权重:")
    alpha_delay = float(input("  时延权重 α_delay (默认1.0): ").strip() or "1.0")
    alpha_energy = float(input("  功耗权重 α_energy (默认0.5): ").strip() or "0.5")
    base_reward_factor = float(input("  基础奖励系数 (默认20): ").strip() or "20")
    base_reward_const = float(input("  基础奖励常数 (默认50): ").strip() or "50")
    load_penalty_factor = float(input("  负载惩罚系数 (默认5): ").strip() or "5")

    print("\n💾 其他:")
    render_interval = int(input("  渲染间隔(轮) (默认100): ").strip() or "100")
    save_path = input("  模型保存路径 (默认ddqn_model): ").strip() or "ddqn_model"

    config = ExperimentConfig(
        num_boards=num_boards,
        num_servers=num_servers,
        wireless_ratio=wireless_ratio,
        episodes=episodes,
        max_steps=max_steps,
        time_step=time_step,
        initial_task_count=initial_task_count,
        task_arrival_rate=(arrival_min, arrival_max),
        task_allocation_interval=task_allocation_interval,
        alpha_delay=alpha_delay,
        alpha_energy=alpha_energy,
        base_reward_factor=base_reward_factor,
        base_reward_const=base_reward_const,
        load_penalty_factor=load_penalty_factor,
        render_interval=render_interval,
        save_path=save_path
    )

    print("\n" + "=" * 80)
    print("✅ 配置已创建!")
    print("=" * 80)

    return config


def select_config():
    """
    选择配置方式:预设或自定义

    返回:
    config: ExperimentConfig对象
    """
    print("\n请选择配置方式:")
    print("1. 使用预设配置")
    print("2. 自定义配置")

    config_choice = input("\n请输入选项(1-2): ").strip()

    if config_choice == '1':
        # 使用预设
        print("\n可用预设:")
        print("  default      - 默认配置(3开发板+1服务器,2000轮)")
        print("  small        - 小规模实验(2开发板+1服务器,500轮)")
        print("  large        - 大规模实验(5开发板+2服务器,3000轮)")
        print("  energy_focused - 功耗优先(功耗权重=2.0)")
        print("  delay_focused  - 时延优先(时延权重=2.0)")
        print("  balanced     - 均衡配置(时延和功耗权重都是1.0)")

        preset = input("\n请输入预设名称 (默认default): ").strip() or 'default'
        config = get_preset_config(preset)

    elif config_choice == '2':
        # 自定义配置
        config = get_custom_config()

    else:
        print("⚠️ 无效选项,使用默认配置")
        config = get_preset_config('default')

    return config


def run_7board_ultimate_comparison():
    """
    [专门针对审稿人] 7 块开发板的终极对比实验
    只测 7 块板子，对比 PPO, SAC, Constrained-RL(无掩码DQN), SLA-DDQN(本文) 和 传统算法
    """
    print("\n" + "=" * 80)
    print("🚀 启动终极对比实验: 真实数据集驱动 + 7 节点环境 + 全 SOTA 算法")
    print("=" * 80)

    num_boards = 7
    # 使用中高负载，保证有一定压力
    config = ExperimentConfig(
        num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
        episodes=2000, max_steps=1000, time_step=5.0,
        task_arrival_rate=(0, 1.5),
        save_path="saved_models/exp_7board_ultimate"
    )

    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]

    # 定义所有要参战的算法
    # 定义所有要参战的算法
    rl_algos = [
        {'name': 'SLA-DDQN (Ours)', 'class': DDQNAgent, 'mask': True},
        {'name': 'PPO-Lagrangian (CRL)', 'class': PPOLagrangianAgent, 'mask': False},  # ✅ 新增标杆
        {'name': 'PPO (Proximal Policy)', 'class': PPOAgent, 'mask': False},
        {'name': 'SAC (Soft Actor-Critic)', 'class': SACAgent, 'mask': False},
        {'name': 'Constrained DQN (Penalty)', 'class': DQNAgent, 'mask': False}
    ]

    baselines = [
        {'name': 'Greedy-Load', 'agent': LoadBalancingScheduler(env.action_dim)},
        {'name': 'Round Robin', 'agent': RoundRobinScheduler(env.action_dim)}
    ]

    all_results = {}

    # 1. 训练所有 RL 算法
    for var in rl_algos:
        name = var['name']
        model_path = f"{config.save_path}_{name.replace(' ', '_')}_final.pt"

        agent = var['class'](env.state_dim, env.action_dim, device_names)
        env.use_action_mask = var['mask']

        if os.path.exists(model_path):
            print(f"\n✅ 找到已有模型，直接加载: {name}")
            agent.load(model_path)
        else:
            print(f"\n🔥 开始训练: {name} (这个过程可能需要十几分钟)...")
            train_rl_agent(agent, env, config, name)
            agent.save(model_path)

        print(f"\n📈 开始评估: {name}...")
        res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='rl')
        all_results[name] = res

    # 2. 评估传统算法
    for var in baselines:
        name = var['name']
        print(f"\n📈 开始评估: {name}...")
        env.use_action_mask = False
        res = evaluate_algorithm(var['agent'], env, episodes=20, algorithm_type='baseline')
        all_results[name] = res

    # 3. 打印符合 IEEE 规范的统计表格 (Mean ± Std)
    algorithm_names = [v['name'] for v in rl_algos] + [v['name'] for v in baselines]
    print_comparison_table(all_results, algorithm_names)

    # ✅ 保存 all_results，供 stats_validation.py 做置信区间 + 显著性检验的后处理
    with open('all_results_7board.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    print("\n✅ all_results 已保存到 all_results_7board.pkl（用于统计检验脚本）")

    # 4. 画图
    print("\n🎨 正在生成学术图表...")
    plt.style.use('default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun']

    metrics_to_plot = [
        ('Reward', 'episode_rewards', 'Average Cumulative Reward'),
        ('SLA Violation (%)', 'sla_violation_rate', 'SLA Violation Rate (%)'),
        ('Latency', 'avg_wait_times', 'Average Latency (s)'),
        ('Energy', 'total_energy', 'Total Energy (J)')
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    colors = ['#d62728', '#8c564b', '#1f77b4', '#ff7f0e', '#7f7f7f', '#2ca02c', '#17becf']

    for i, (title, data_key, ylabel) in enumerate(metrics_to_plot):
        ax = axes[i]
        means = [np.mean(all_results[name][data_key]) for name in algorithm_names]
        stds = [np.std(all_results[name][data_key]) for name in algorithm_names]

        bars = ax.bar(algorithm_names, means, yerr=stds, capsize=5, color=colors[:len(algorithm_names)],
                      edgecolor='black', alpha=0.8)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xticklabels(algorithm_names, rotation=20, ha='right')
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            txt = f"{height:.1f}" if "Energy" not in title else f"{int(height)}"
            ax.text(bar.get_x() + bar.get_width() / 2, height + max(means) * 0.05, txt, ha='center', va='bottom',
                    fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('paper_fig_7board_ultimate_comparison.png', dpi=300)
    print("✅ 终极实验完成！图表已保存为 paper_fig_7board_ultimate_comparison.png")


def run_ablation_study(num_boards=7, episodes=2000, eval_episodes=20, seed=42):
    """
    [专门针对审稿人] 消融实验：分离 SLA-DDQN 四个核心组件各自的贡献
    SLA-DDQN = Dueling 架构 + Double-Q + 动作掩码(masking) + 优先级感知奖励 + PER

    5 个变体:
      1. SLA-DDQN (Full)      : masking✓ dueling✓ priority-reward✓ PER✓
      2. w/o Masking          : masking✗ dueling✓ priority-reward✓ PER✓
      3. w/o Dueling          : masking✓ dueling✗ priority-reward✓ PER✓
      4. w/o Priority Reward  : masking✓ dueling✓ priority-reward✗ PER✓
      5. w/o PER              : masking✓ dueling✓ priority-reward✓ PER✗
    """
    print("\n" + "=" * 80)
    print("🔬 启动消融实验: 分离 Masking / Dueling / Priority-Reward / PER 的贡献")
    print("=" * 80)

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    config = ExperimentConfig(
        num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
        episodes=episodes, max_steps=1000, time_step=5.0,
        task_arrival_rate=(0, 1.5),
        save_path="saved_models/exp_ablation"
    )

    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]

    # 每个变体: (名称, dueling, use_action_mask, use_priority_reward, use_per)
    variants = [
        {'name': 'SLA-DDQN (Full)',     'dueling': True,  'mask': True,  'prio_reward': True,  'per': True},
        {'name': 'w/o Masking',         'dueling': True,  'mask': False, 'prio_reward': True,  'per': True},
        {'name': 'w/o Dueling',         'dueling': False, 'mask': True,  'prio_reward': True,  'per': True},
        {'name': 'w/o Priority Reward', 'dueling': True,  'mask': True,  'prio_reward': False, 'per': True},
        {'name': 'w/o PER',             'dueling': True,  'mask': True,  'prio_reward': True,  'per': False},
    ]

    all_results = {}

    for var in variants:
        name = var['name']
        model_path = f"{config.save_path}_{name.replace(' ', '_').replace('/', '-')}_final.pt"

        # 训练/评估前，把 env 的三个开关都设置成该变体对应的状态
        env.use_action_mask = var['mask']
        env.use_priority_reward = var['prio_reward']

        agent = DDQNAgent(env.state_dim, env.action_dim, device_names,
                           dueling=var['dueling'], use_per=var['per'])

        if os.path.exists(model_path):
            print(f"\n✅ 找到已有模型，直接加载: {name}")
            agent.load(model_path)
        else:
            print(f"\n🔥 开始训练: {name} ...")
            train_rl_agent(agent, env, config, name)
            agent.save(model_path)

        # 固定评估随机种子，确保 5 个变体面对相同的任务流(公平对比)
        np.random.seed(seed + 10000)
        random.seed(seed + 10000)
        torch.manual_seed(seed + 10000)

        print(f"\n📈 开始评估: {name}...")
        res = evaluate_algorithm(agent, env, episodes=eval_episodes, algorithm_type='rl')
        all_results[name] = res

    # 打印 IEEE 风格统计表格 (Mean ± Std)
    algorithm_names = [v['name'] for v in variants]
    print_comparison_table(all_results, algorithm_names)

    # 保存，供 stats_validation.py 做置信区间/显著性检验的后处理
    with open('ablation_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    print("\n✅ 消融实验完成，结果已保存到 ablation_results.pkl")

    return all_results


def run_multiseed_validation(seeds=(42, 123, 2024), num_boards=7, episodes=2000, eval_episodes=20):
    """
    [专门针对审稿人 Comment 5 - 方案B] 多随机种子稳健性验证
    只对 SLA-DDQN 和两个最强基线 (PPO-Lagrangian, Penalty-based Constrained DQN)
    各自独立训练 len(seeds) 次(不同初始化+不同训练随机性)，验证性能排名
    是否是某一次训练"撞运气"得到的结果，而非全部 7 个算法都重跑多种子
    (计算量过大，且并非审稿人真正关心的点)。

    输出:
      seed_level_results[algo_name][metric] = 该算法在每个 seed 下、
        20 个评估 episode 的均值组成的列表，长度 = len(seeds)
        例如 seed_level_results['SLA-DDQN (Ours)']['sla_violation_rate'] = [41.2, 43.9, 40.1]
      -> 论文里报告 mean ± std(这 3 个数)，用于证明排名在不同种子下保持一致，
         而不是对 n=3 做假设检验(样本量太小，检验功效不足，不适合用 p-value 论证)。
    """
    print("\n" + "=" * 80)
    print(f"🎲 启动多种子稳健性验证: seeds={seeds}")
    print("=" * 80)

    target_algos = [
        {'name': 'SLA-DDQN (Ours)',              'class': DDQNAgent, 'mask': True,
         'kwargs': {'dueling': True, 'use_per': True}},
        {'name': 'PPO-Lagrangian (CRL)',          'class': PPOLagrangianAgent, 'mask': False, 'kwargs': {}},
        {'name': 'Penalty-based Constrained DQN', 'class': DQNAgent, 'mask': False, 'kwargs': {}},
    ]

    seed_level_results = {
        algo['name']: {'episode_rewards': [], 'sla_violation_rate': [],
                        'avg_wait_times': [], 'total_energy': []}
        for algo in target_algos
    }
    raw_per_seed = {}  # (algo_name, seed) -> 完整的 20-episode 原始结果，留作补充材料/复核用

    for seed in seeds:
        print(f"\n{'='*80}\n🌱 SEED = {seed}\n{'='*80}")

        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        config = ExperimentConfig(
            num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
            episodes=episodes, max_steps=1000, time_step=5.0,
            task_arrival_rate=(0, 1.5),
            save_path=f"saved_models/exp_multiseed_s{seed}"
        )
        env = TaskSchedulingEnv(config=config)
        device_names = [d.name for d in env.devices]

        for algo in target_algos:
            name = algo['name']
            model_path = f"{config.save_path}_{name.replace(' ', '_').replace('/', '-')}_final.pt"

            agent = algo['class'](env.state_dim, env.action_dim, device_names, **algo['kwargs'])
            env.use_action_mask = algo['mask']

            if os.path.exists(model_path):
                print(f"✅ seed={seed} 已有模型，直接加载: {name}")
                agent.load(model_path)
            else:
                print(f"🔥 seed={seed} 开始训练: {name} ...")
                train_rl_agent(agent, env, config, f"{name} (seed{seed})")
                agent.save(model_path)

            # 同一 seed 下，固定评估随机种子，确保 3 个算法面对相同任务流(公平对比)
            np.random.seed(seed + 10000)
            random.seed(seed + 10000)
            torch.manual_seed(seed + 10000)

            print(f"📈 seed={seed} 评估: {name}...")
            res = evaluate_algorithm(agent, env, episodes=eval_episodes, algorithm_type='rl')

            raw_per_seed[(name, seed)] = res
            for metric in seed_level_results[name]:
                seed_level_results[name][metric].append(float(np.mean(res[metric])))

    # 保存
    with open('multiseed_results.pkl', 'wb') as f:
        pickle.dump({'seed_level': seed_level_results, 'raw': raw_per_seed, 'seeds': list(seeds)}, f)

    # 打印 seed 级别汇总 (mean ± std across seeds)
    print("\n" + "=" * 90)
    print(f"多种子稳健性验证结果汇总 (n={len(seeds)} seeds: {seeds})")
    print("=" * 90)
    for name, metrics in seed_level_results.items():
        print(f"\n{name}:")
        for metric, vals in metrics.items():
            print(f"  {metric:<22}: per-seed = {[round(v, 2) for v in vals]}  "
                  f"->  mean±std = {np.mean(vals):.2f} ± {np.std(vals):.2f}")

    print("\n✅ 多种子验证完成，结果已保存到 multiseed_results.pkl")
    return seed_level_results, raw_per_seed


def run_pareto_sweep(ab_list, result_tag, num_boards=7, episodes=2000, eval_episodes=20, seed=42):
    """
    [专门针对审稿人 R3-5] 奖励权重 (alpha, beta) 的密集扫描，
    用于绘制 违约率/奖励 vs 能耗 的 Pareto 前沿曲线，
    取代原来只测 3 个手选组合(Latency-First/Balanced/Energy-First)的做法。

    ab_list: [(alpha, beta), ...] 本次要跑的 (alpha, beta) 组合列表
    result_tag: 结果文件后缀，例如 'part1' / 'part2'，方便两台机器分开跑、
                互不覆盖，跑完用 pareto_merge_and_plot.py 合并

    只训练 SLA-DDQN 一个算法(其余 baseline 不受奖励权重影响，无需重跑)，
    每个 (alpha, beta) 组合都是独立训练，互不共享参数。
    """
    print("\n" + "=" * 80)
    print(f"🎯 启动 Pareto 前沿扫描 [{result_tag}]: {len(ab_list)} 个 (alpha, beta) 组合")
    print(f"   {ab_list}")
    print("=" * 80)

    results = {}  # (alpha, beta) -> evaluate_algorithm() 返回的结果字典

    for alpha, beta in ab_list:
        tag_name = f"alpha{alpha}_beta{beta}"
        print(f"\n{'='*80}\n🔥 (alpha={alpha}, beta={beta})\n{'='*80}")

        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        config = ExperimentConfig(
            num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
            episodes=episodes, max_steps=1000, time_step=5.0,
            task_arrival_rate=(0, 1.5),
            alpha_delay=alpha, alpha_energy=beta,          # ✅ 本次扫描的核心变量
            save_path=f"saved_models/exp_pareto_{tag_name}"
        )
        env = TaskSchedulingEnv(config=config)
        device_names = [d.name for d in env.devices]

        model_path = f"{config.save_path}_SLA-DDQN_final.pt"
        agent = DDQNAgent(env.state_dim, env.action_dim, device_names,
                           dueling=True, use_per=True)
        env.use_action_mask = True

        if os.path.exists(model_path):
            print(f"✅ 已有模型，直接加载: {tag_name}")
            agent.load(model_path)
        else:
            print(f"🔥 开始训练: {tag_name} ...")
            train_rl_agent(agent, env, config, f"SLA-DDQN ({tag_name})")
            agent.save(model_path)

        # 固定评估随机种子，确保不同 (alpha,beta) 组合面对相同任务流(公平对比)
        np.random.seed(seed + 10000)
        random.seed(seed + 10000)
        torch.manual_seed(seed + 10000)

        print(f"📈 评估: {tag_name}...")
        res = evaluate_algorithm(agent, env, episodes=eval_episodes, algorithm_type='rl')
        results[(alpha, beta)] = res

        print(f"   -> 奖励={np.mean(res['episode_rewards']):.1f}  "
              f"违约率={np.mean(res['sla_violation_rate']):.2f}%  "
              f"能耗={np.mean(res['total_energy']):.1f}")

    # 保存，供 pareto_merge_and_plot.py 合并两台机器的结果
    save_path = f'pareto_results_{result_tag}.pkl'
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n✅ Pareto 扫描 [{result_tag}] 完成，已保存到 {save_path}")

    return results


# ============ 修改后的主函数 ============
def main():
    """主函数"""
    print("=" * 80)
    print("基于DDQN的任务调度系统 - 算法对比版")
    print("=" * 80)
    import os
    print("\n请选择运行模式:")
    print("1. 使用已训练DDQN,训练其他算法并对比")
    print("2. 使用已训练DDQN,仅与传统算法对比(不训练新算法)")
    print("3. 从头训练所有算法并对比")
    print("4. 训练新的DDQN模型")
    print("5. [仅绘图] 读取已保存的数据并生成图表")
    print("11. [审稿人特供] 运行 7 节点 PPO/SAC/DQN 终极对比实验")  # <--- 新增这行
    print("12. [审稿人特供-消融] 运行消融实验 (masking/dueling/priority-reward/PER)")  # ✅ 新增
    print("13. [审稿人特供-多种子] 运行 SLA-DDQN + 2个最强基线 的多随机种子验证")  # ✅ 新增
    print("    (Pareto 前沿扫描请用独立脚本 pareto_sweep_part1.py / part2.py 分开跑)")  # ✅ 新增提示
    print("14. [审稿人特供-Table9/10/11补方差] 复用已训练模型，补充信道敏感性实验的均值±方差")  # ✅ 新增
    choice = input("\n请输入选项(1-14): ").strip()

    if choice == '1':
        # 使用已训练DDQN,训练其他算法并对比
        print("\n请提供已训练DDQN的文件:")
        ddqn_model_path = input("模型文件路径 (例如: ddqn_model_best.pt): ").strip()
        ddqn_config_path = input("配置文件路径 (例如: ddqn_model_config.json): ").strip()

        if not os.path.exists(ddqn_model_path):
            print(f"❌ 错误:模型文件 {ddqn_model_path} 不存在!")
            return

        if not os.path.exists(ddqn_config_path):
            print(f"❌ 错误:配置文件 {ddqn_config_path} 不存在!")
            return

        all_results, training_histories = train_other_algorithms_with_existing_ddqn(
            ddqn_model_path, ddqn_config_path
        )

    elif choice == '2':
        # 仅评估,不训练新算法
        print("\n请提供已训练DDQN的文件:")
        ddqn_model_path = input("模型文件路径 (例如: ddqn_model_best.pt): ").strip()
        ddqn_config_path = input("配置文件路径 (例如: ddqn_model_config.json): ").strip()

        if not os.path.exists(ddqn_model_path):
            print(f"❌ 错误:模型文件 {ddqn_model_path} 不存在!")
            return

        if not os.path.exists(ddqn_config_path):
            print(f"❌ 错误:配置文件 {ddqn_config_path} 不存在!")
            return

        all_results = evaluate_with_existing_ddqn_only(
            ddqn_model_path, ddqn_config_path
        )

    elif choice == '3':
        # 从头训练所有算法
        config = select_config()  # ✅ 使用新的配置选择函数
        all_results, training_histories = train_all_algorithms(config)

    elif choice == '4':
        # 训练新的DDQN
        config = select_config()  # ✅ 使用新的配置选择函数
        history = train_agent_with_config(config, save_config=True)
        plot_training_history(history, config.num_servers + config.num_boards)

        print(f"\n✅ DDQN训练完成!")
        print(f"   模型文件: {config.save_path}_best.pt")
        print(f"   配置文件: {config.save_path}_config.json")
        print(f"\n💡 提示:下次可以使用选项1或2来对比这个模型")
    elif choice == '5':
        # --- 论文第 5.4 节：多维可扩展性对比 (重点展示 SLA 违约) ---
        print("\n🚀 正在启动综合对比评估 (含 SLA 违约率分析)...")

        scenarios = [
            {"boards": 3, "rate": [0, 1], "desc": "物理原型规模"},
            {"boards": 5, "rate": [0, 1], "desc": "小规模扩展"},
            {"boards": 7, "rate": [0, 2], "desc": "中规模扩展"},
            {"boards": 10, "rate": [0, 2], "desc": "基准优化规模"},
            {"boards": 13, "rate": [1, 2], "desc": "大规模压力测试"}
        ]

        # 增加 SLA Violation Rate
        metrics_data = {
            'Latency': {'DDQN (Ours)': [], 'Round Robin': [], 'Random': [], 'Greedy': []},
            'Energy': {'DDQN (Ours)': [], 'Round Robin': [], 'Random': [], 'Greedy': []},
            'Reward': {'DDQN (Ours)': [], 'Round Robin': [], 'Random': [], 'Greedy': []},
            'SLA Violation': {'DDQN (Ours)': [], 'Round Robin': [], 'Random': [], 'Greedy': []}  # ✅ 替换了 Completed
        }
        x_axis = []

        for scen in scenarios:
            num_boards = scen['boards']
            print(f"\n{'=' * 80}")
            print(f"🔥 场景评估: {num_boards} 块开发板 | 任务率: {scen['rate']}")

            # ... (配置构建部分不变，省略以节省空间) ...
            model_folder_name = f"scale_exp_{num_boards}boards"
            current_config = ExperimentConfig(
                num_boards=num_boards, num_servers=1, wireless_ratio=0.5,
                episodes=1, max_steps=1000, time_step=5.0, initial_task_count=5,
                task_arrival_rate=scen['rate'], task_allocation_interval=1,
                alpha_delay=1.0, alpha_energy=0.5, base_reward_factor=20.0,
                base_reward_const=50.0, load_penalty_factor=5.0,
                save_path=model_folder_name
            )
            env = TaskSchedulingEnv(config=current_config)
            device_names = [d.name for d in env.devices]
            model_path = f"{model_folder_name}_best.pt"

            if not os.path.exists(model_path):
                print(f"❌ 跳过: 未找到模型 {model_path}")
                continue
            x_axis.append(num_boards)

            # 1. DDQN
            print("  [1/4] 评估 DDQN...")
            ddqn_agent = DDQNAgent(env.state_dim, env.action_dim, device_names=device_names)
            ddqn_agent.load(model_path)
            res = evaluate_algorithm(ddqn_agent, env, episodes=20, algorithm_type='rl')

            metrics_data['Latency']['DDQN (Ours)'].append(np.mean(res['avg_wait_times']))
            metrics_data['Energy']['DDQN (Ours)'].append(np.mean(res['total_energy']))
            metrics_data['Reward']['DDQN (Ours)'].append(np.mean(res['episode_rewards']))
            metrics_data['SLA Violation']['DDQN (Ours)'].append(np.mean(res['sla_violation_rate']))  # ✅

            # 2. Baselines
            baselines = [
                ('Round Robin', RoundRobinScheduler(env.action_dim)),
                ('Random', RandomScheduler(env.action_dim)),
                ('Greedy', ShortestQueueScheduler(env.action_dim))
            ]
            for i, (name, agent) in enumerate(baselines):
                print(f"  [{i + 2}/4] 评估 {name}...")
                base_res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='baseline')
                metrics_data['Latency'][name].append(np.mean(base_res['avg_wait_times']))
                metrics_data['Energy'][name].append(np.mean(base_res['total_energy']))
                metrics_data['Reward'][name].append(np.mean(base_res['episode_rewards']))
                metrics_data['SLA Violation'][name].append(np.mean(base_res['sla_violation_rate']))  # ✅

        # --- 画图 ---
        if len(x_axis) > 0:
            print("\n📊 正在生成包含违约率的对比图...")
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))

            styles = {
                'DDQN (Ours)': {'color': '#d62728', 'marker': 'o', 'width': 3, 'style': '-'},
                'Round Robin': {'color': '#7f7f7f', 'marker': 's', 'width': 2, 'style': '--'},
                'Random': {'color': '#ff7f0e', 'marker': '^', 'width': 2, 'style': '--'},
                'Greedy': {'color': '#1f77b4', 'marker': 'x', 'width': 2, 'style': '-.'}
            }

            # ✅ 将第四个图改为 SLA Violation Rate
            subplots_config = [
                ('Latency', axes[0, 0], 'Average Latency (s)', '(Lower is Better)'),
                ('Energy', axes[0, 1], 'Total Energy (J)', '(Lower is Better)'),
                ('Reward', axes[1, 0], 'Average Reward', '(Higher is Better)'),
                ('SLA Violation', axes[1, 1], 'SLA Violation Rate (%)', '(Lower is Better)')
            ]

            for metric_name, ax, ylabel, note in subplots_config:
                for algo_name, y_values in metrics_data[metric_name].items():
                    st = styles.get(algo_name, {})
                    ax.plot(x_axis, y_values,
                            label=algo_name,
                            color=st.get('color'),
                            marker=st.get('marker'),
                            linewidth=st.get('width'),
                            linestyle=st.get('style'),
                            markersize=8)

                    # 在 DDQN 和 Greedy 的点上标数值 (仅在 SLA 图上)
                    if metric_name == 'SLA Violation' and algo_name in ['DDQN (Ours)', 'Greedy']:
                        for x, y in zip(x_axis, y_values):
                            ax.text(x, y + 1, f"{y:.1f}%", ha='center', va='bottom', fontsize=9)

                ax.set_title(f'{metric_name} vs. Node Scale {note}', fontsize=14, fontweight='bold')
                ax.set_xlabel('Number of Edge Nodes', fontsize=12)
                ax.set_ylabel(ylabel, fontsize=12)
                ax.grid(True, linestyle='--', alpha=0.6)
                ax.set_xticks(x_axis)

                if metric_name == 'Latency':
                    ax.legend(fontsize=10)

            plt.tight_layout()
            plt.savefig('scalability_analysis_with_sla.png', dpi=300)
            print("🎉 图表已保存！请查看右下角的 SLA Violation Rate 子图。")
    elif choice == '6':
        # --- 批量重新训练模型 (为 Option 5 准备数据) ---
        print("\n🚀 正在启动批量模型重训 (3 -> 13 块板子)...")
        print("⚠️ 提示: 训练过程可能较长，训练完成后可直接使用【选项 5】进行画图。")

        # 定义与 Option 5 完全一致的实验场景
        scenarios = [
            {"boards": 3, "rate": [0, 1], "desc": "物理原型规模"},
            {"boards": 5, "rate": [0, 1], "desc": "小规模扩展"},
            {"boards": 7, "rate": [0, 2], "desc": "中规模扩展"},
            {"boards": 10, "rate": [0, 2], "desc": "基准优化规模"},
            {"boards": 13, "rate": [1, 2], "desc": "大规模压力测试"}
        ]

        for i, scen in enumerate(scenarios):
            num_boards = scen['boards']
            rate = scen['rate']

            print(f"\n{'=' * 80}")
            print(f"🔄 [进度 {i + 1}/{len(scenarios)}] 正在训练场景: {num_boards} 块开发板 | 任务率: {rate}")
            print(f"{'=' * 80}")

            # 1. 构造训练配置
            # 注意: 这里使用较多的 episodes (如 800-1000) 以确保模型收敛
            # save_path 必须与 Option 5 读取的路径一致
            model_folder_name = f"scale_exp_{num_boards}boards"

            train_config = ExperimentConfig(
                num_boards=num_boards,
                num_servers=1,
                wireless_ratio=1,
                episodes=1000,  # 训练轮数，建议 800-1000 以保证效果
                max_steps=1000,  # 每轮最大步数
                time_step=5.0,  # 时间步长
                initial_task_count=5,
                task_arrival_rate=rate,  # 关键：负载随规模增加
                task_allocation_interval=1,
                alpha_delay=1.0,
                alpha_energy=0.5,
                base_reward_factor=20.0,
                base_reward_const=50.0,
                load_penalty_factor=5.0,
                render_interval=200,  # 减少渲染频率以加快训练
                save_path=model_folder_name
            )

            # 2. 开始训练
            # train_agent_with_config 会自动保存 _best.pt 和 _final.pt
            print(f"  📂 模型保存路径: {model_folder_name}")
            try:
                train_agent_with_config(train_config, save_config=True)
                print(f"  ✅ 场景 [{num_boards}板] 训练完成！")
            except Exception as e:
                print(f"  ❌ 场景 [{num_boards}板] 训练出错: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "=" * 80)
        print("🎉 所有模型训练完成！")
        print("👉 现在请重新运行程序并选择【选项 5】来生成对比图表。")
        print("=" * 80)
    elif choice == '7':
        print("\n" + "=" * 60)
        print("🧪 论文分步实验模式 (结果自动保存)")
        print("=" * 60)
        print("1. 运行实验1: 学习率收敛性分析 (耗时中等)")
        print("2. 运行实验2: 奖励权重影响分析 (耗时较短)")
        print("3. 运行实验3: 系统扩展性对比 (耗时最长)")
        print("4. [新增] 运行实验4: 核心机制消融实验 (验证 Mask 和 Shaping)")
        print("5. [仅绘图] 读取已保存的数据并生成图表")

        sub_choice = input("\n请选择子任务 (1-5): ").strip()

        # ==========================================
        # 实验 1: 学习率 (Run)
        # ==========================================
        if sub_choice == '1':
            print("\n🚀 [实验1] 启动: 学习率收敛性分析...")
            lr_candidates = [1e-3, 5e-4, 1e-4]
            lr_results = {}

            # 基础配置 (7板1服, 全无线)
            base_config = ExperimentConfig(
                num_boards=7, num_servers=1, wireless_ratio=1.0,
                episodes=600, max_steps=1000, time_step=5.0,
                alpha_delay=1.0, alpha_energy=1.0,
                save_path="saved_models/exp1_lr"
            )

            for lr in lr_candidates:
                print(f"\n>> 正在训练 LR = {lr} ...")
                env = TaskSchedulingEnv(config=base_config)
                # 注意：这里我们手动传入 learning_rate
                agent = DDQNAgent(env.state_dim, env.action_dim,
                                  device_names=[d.name for d in env.devices],
                                  learning_rate=lr)

                # 训练
                hist = train_rl_agent(agent, env, base_config, f"LR_{lr}")
                lr_results[str(lr)] = hist['episode_rewards']

                # 保存模型权重
                agent.save(f"saved_models/exp1_ddqn_lr_{lr}_final.pt")

            # 保存数据
            save_experiment_data("exp1_data.json", lr_results)
            print("\n✅ 实验1完成。请选择子选项 5 进行绘图。")

        # ==========================================
        # 实验 2: 权重 (Run)
        # ==========================================
        elif sub_choice == '2':
            print("\n🚀 [实验2] 启动: 奖励权重分析...")
            weight_settings = [
                {'delay': 1.0, 'energy': 0.5, 'label': 'Delay-First'},
                {'delay': 1.0, 'energy': 1.0, 'label': 'Balanced'},
                {'delay': 0.5, 'energy': 1.0, 'label': 'Energy-First'}
            ]

            weight_data = {'labels': [], 'Latency': [], 'Energy': [], 'Reward': [], 'SLA': []}

            for ws in weight_settings:
                print(f"\n>> 正在测试权重: {ws['label']} ...")
                config = ExperimentConfig(
                    num_boards=7, num_servers=1, wireless_ratio=1.0,
                    episodes=600, max_steps=1000, time_step=5.0,
                    alpha_delay=ws['delay'], alpha_energy=ws['energy'],
                    save_path=f"saved_models/exp2_weight_{ws['label']}"
                )

                env = TaskSchedulingEnv(config=config)
                agent = DDQNAgent(env.state_dim, env.action_dim, [d.name for d in env.devices])

                # 训练
                train_rl_agent(agent, env, config, "DDQN")
                agent.save(f"{config.save_path}_final.pt")

                # 评估
                res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='rl')

                weight_data['labels'].append(ws['label'])
                weight_data['Latency'].append(np.mean(res['avg_wait_times']))
                weight_data['Energy'].append(np.mean(res['total_energy']))
                weight_data['Reward'].append(np.mean(res['episode_rewards']))
                weight_data['SLA'].append(np.mean(res['sla_violation_rate']))

            save_experiment_data("exp2_data.json", weight_data)
            print("\n✅ 实验2完成。请选择子选项 5 进行绘图。")

        # ==========================================
        # 实验 3: 扩展性 (Run)
        # ==========================================
        elif sub_choice == '3':
            print("\n🚀 [实验3] 启动: 系统扩展性对比 (耗时较长)...")
            scenarios = [3, 5, 7, 10, 13]

            # 结果容器
            scalability_data = {
                'x_axis': scenarios,
                'Latency': {'DDQN': [], 'Round Robin': [], 'Random': [], 'Greedy-Load': []},
                'Energy': {'DDQN': [], 'Round Robin': [], 'Random': [], 'Greedy-Load': []},
                'SLA': {'DDQN': [], 'Round Robin': [], 'Random': [], 'Greedy-Load': []},
                'Task': {'DDQN': [], 'Round Robin': [], 'Random': [], 'Greedy-Load': []}
            }

            for n_boards in scenarios:
                print(f"\n{'=' * 40}")
                print(f"🔥 正在测试规模: {n_boards} 开发板")
                print(f"{'=' * 40}")

                # 1. 训练 DDQN
                config = ExperimentConfig(
                    num_boards=n_boards, num_servers=1, wireless_ratio=1.0,
                    episodes=600, max_steps=1000, time_step=5.0,
                    alpha_delay=1.0, alpha_energy=0.5,  # 均衡配置
                    task_arrival_rate=(0, 1),
                    save_path=f"saved_models/exp3_scale_{n_boards}"
                )

                env = TaskSchedulingEnv(config=config)
                device_names = [d.name for d in env.devices]

                print("  [1/2] 训练 DDQN ...")
                agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
                train_rl_agent(agent, env, config, "DDQN")
                agent.save(f"{config.save_path}_final.pt")

                # 评估 DDQN
                res_ddqn = evaluate_algorithm(agent, env, 20, 'rl')
                scalability_data['Latency']['DDQN'].append(np.mean(res_ddqn['avg_wait_times']))
                scalability_data['Energy']['DDQN'].append(np.mean(res_ddqn['total_energy']))
                scalability_data['SLA']['DDQN'].append(np.mean(res_ddqn['sla_violation_rate']))
                scalability_data['Task']['DDQN'].append(np.mean(res_ddqn['completed_tasks']))

                # 2. 评估基准算法
                print("  [2/2] 评估基准算法 ...")
                baselines = [
                    ('Round Robin', RoundRobinScheduler(env.action_dim)),
                    ('Random', RandomScheduler(env.action_dim)),
                    ('Greedy-Load', LoadBalancingScheduler(env.action_dim))
                ]

                for name, base_agent in baselines:
                    res_base = evaluate_algorithm(base_agent, env, 20, 'baseline')
                    scalability_data['Latency'][name].append(np.mean(res_base['avg_wait_times']))
                    scalability_data['Energy'][name].append(np.mean(res_base['total_energy']))
                    scalability_data['SLA'][name].append(np.mean(res_base['sla_violation_rate']))
                    scalability_data['Task'][name].append(np.mean(res_base['completed_tasks']))

                # 断点保存
                save_experiment_data("exp3_data_partial.json", scalability_data)

            save_experiment_data("exp3_data.json", scalability_data)
            print("\n✅ 实验3完成。请选择子选项 5 进行绘图。")

            # ==========================================
            # 实验 4: 核心机制消融与基准对比 (全算法对比)
            # ==========================================
        elif sub_choice == '4':
            print("\n🚀 [实验4] 启动: 核心机制验证 (SLA-DDQN vs Standard vs Baselines)...")
            print("   (智能检测：如果模型文件已存在，将跳过 RL 训练直接评估)")


            # --- 1. 定义 RL 变体 ---
            rl_variants = [
                {'name': 'SLA-DDQN (Ours)', 'mask': True},
                {'name': 'Standard DDQN', 'mask': False}
            ]

            # --- 2. 初始化数据结构 ---
            ablation_results = {
                'train_rewards': {},  # 训练收敛曲线 (仅 RL 有)
                'sla_rates': {},  # SLA 违约率
                'eval_rewards': {},  # 评估阶段平均奖励 (所有算法都有!)
                'eval_tasks': {},  # 评估阶段完成任务数
                'eval_energy': {}  # 评估阶段总能耗
            }

            # 统一配置 (7板1服)
            # 建议: episodes=800 以保证 RL 充分收敛
            config = ExperimentConfig(
                num_boards=7, num_servers=1, wireless_ratio=1.0,
                episodes=800, max_steps=1000, time_step=5.0,
                alpha_delay=1.0, alpha_energy=0.5,
                save_path="saved_models/exp4_ablation"
            )

            # 创建通用环境用于评估
            eval_env = TaskSchedulingEnv(config=config)

            # ==========================================
            # 第一步: 评估 RL 算法 (SLA-DDQN & Standard)
            # ==========================================
            for var in rl_variants:
                print(f"\n{'=' * 40}")
                print(f"🔥 正在处理 RL 变体: {var['name']}")
                print(f"{'=' * 40}")

                # 针对不同变体微调配置 (主要是 mask)
                current_config = ExperimentConfig(
                    num_boards=7, num_servers=1, wireless_ratio=1.0,
                    episodes=800, max_steps=1000, time_step=5.0,
                    alpha_delay=1.0, alpha_energy=0.5,
                    use_action_mask=var['mask'],
                    save_path=f"saved_models/exp4_{var['name'].replace(' ', '_')}"
                )

                env = TaskSchedulingEnv(config=current_config)
                device_names = [d.name for d in env.devices]
                agent = DDQNAgent(env.state_dim, env.action_dim, device_names)
                model_file = f"{current_config.save_path}_final.pt"

                # 训练或加载
                if os.path.exists(model_file):
                    print(f"✅ 检测到已存在模型: {model_file}")
                    print("⏩ 跳过训练，直接加载...")
                    agent.load(model_file)
                    # 尝试恢复训练曲线
                    old_data = load_experiment_data("exp4_ablation_data.json")
                    if old_data and 'train_rewards' in old_data and var['name'] in old_data['train_rewards']:
                        ablation_results['train_rewards'][var['name']] = old_data['train_rewards'][var['name']]
                    else:
                        ablation_results['train_rewards'][var['name']] = []
                else:
                    print(f"❌ 未找到模型，开始重新训练...")
                    history = train_rl_agent(agent, env, current_config, "DDQN")
                    agent.save(model_file)
                    ablation_results['train_rewards'][var['name']] = history['episode_rewards']

                # 评估
                print(f"  -> 开始评估 {var['name']}...")
                res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='rl')

                ablation_results['sla_rates'][var['name']] = np.mean(res['sla_violation_rate'])
                ablation_results['eval_rewards'][var['name']] = np.mean(res['episode_rewards'])
                ablation_results['eval_tasks'][var['name']] = np.mean(res['completed_tasks'])
                ablation_results['eval_energy'][var['name']] = np.mean(res['total_energy'])

            # ==========================================
            # 第二步: 评估传统基准算法
            # ==========================================
            print(f"\n{'=' * 40}")
            print(f"🏗️ 正在评估传统基准算法...")
            print(f"{'=' * 40}")

            baselines = [
                ('Greedy-Load', LoadBalancingScheduler(eval_env.action_dim)),
                ('Round Robin', RoundRobinScheduler(eval_env.action_dim)),
                ('Random', RandomScheduler(eval_env.action_dim))
            ]

            for name, baseline_agent in baselines:
                print(f"  -> 评估 {name} ...")
                # 传统算法评估时会重置环境，所以可以直接用 eval_env
                # 它们也会返回 episode_rewards !
                res = evaluate_algorithm(baseline_agent, eval_env, episodes=20, algorithm_type='baseline')

                ablation_results['sla_rates'][name] = np.mean(res['sla_violation_rate'])
                ablation_results['eval_rewards'][name] = np.mean(res['episode_rewards'])  # ✅ 记录奖励
                ablation_results['eval_tasks'][name] = np.mean(res['completed_tasks'])
                ablation_results['eval_energy'][name] = np.mean(res['total_energy'])

                print(
                    f"     [Result] {name} - SLA: {np.mean(res['sla_violation_rate']):.2f}%, Reward: {np.mean(res['episode_rewards']):.1f}")

            # 保存所有数据
            save_experiment_data("exp4_ablation_data.json", ablation_results)
            print("\n✅ 实验4 (RL + Baselines) 完成。请选择子选项 5 进行绘图。")

        # ==========================================
        # 绘图模式 (Plot Only)
        # ==========================================
        elif sub_choice == '5':
            print("\n🎨 [绘图模式] 生成包含基准对比的 IEEE 风格图表...")
            import seaborn as sns

            # --- 风格设置 ---
            plt.style.use('default')
            plt.rcParams['font.family'] = 'serif'
            plt.rcParams['font.serif'] = ['Times New Roman']
            plt.rcParams['axes.labelsize'] = 14
            plt.rcParams['xtick.labelsize'] = 11
            plt.rcParams['ytick.labelsize'] = 12
            plt.rcParams['legend.fontsize'] = 11

            # --- 颜色与顺序定义 ---
            # 定义固定顺序，确保 Ours 在最左边，Standard 第二，基准在右边
            ORDER_LIST = [
                'SLA-DDQN (Ours)',
                'Standard DDQN',
                'Greedy-Load',
                'Round Robin',
                'Random'
            ]

            # 定义颜色映射
            COLOR_MAP = {
                'SLA-DDQN (Ours)': '#D62728',  # 红
                'Standard DDQN': '#7F7F7F',  # 深灰
                'Greedy-Load': '#1F77B4',  # 蓝
                'Round Robin': '#AEC7E8',  # 浅蓝
                'Random': '#FFBB78'  # 浅橙
            }

            # 定义纹理映射 (黑白打印也能看清)
            HATCH_MAP = {
                'SLA-DDQN (Ours)': '//',
                'Standard DDQN': '..',
                'Greedy-Load': '',
                'Round Robin': '',
                'Random': ''
            }

            # 读取数据
            a_data = load_experiment_data("exp4_ablation_data.json")

            if a_data:
                # 1. 训练收敛曲线 (只画 RL 的)
                has_train_data = False
                for k, v in a_data.get('train_rewards', {}).items():
                    if len(v) > 0: has_train_data = True

                if has_train_data:
                    plt.figure(figsize=(8, 5))
                    for name, rewards in a_data['train_rewards'].items():
                        if not rewards: continue
                        smoothed = pd.Series(rewards).rolling(window=50).mean()

                        color = COLOR_MAP.get(name, 'black')
                        ls = '-' if "Ours" in name else '--'
                        lw = 2.5 if "Ours" in name else 2.0

                        plt.plot(smoothed, label=name, color=color, linestyle=ls, linewidth=lw)

                    plt.xlabel('Training Episodes', fontweight='bold')
                    plt.ylabel('Average Reward', fontweight='bold')
                    plt.grid(True, linestyle=':', alpha=0.6)
                    plt.legend(frameon=True, fancybox=False, edgecolor='black')
                    plt.tight_layout()
                    plt.savefig('paper_fig_ablation_convergence.png', dpi=300)
                    print("  -> 生成 paper_fig_ablation_convergence.png")

                # 2. 批量生成 4 张柱状图 (SLA, Reward, Task, Energy)
                metrics = [
                    ('sla_rates', 'SLA Violation Rate (%)', 'paper_fig_sla_all.png', 'Reliability Comparison'),
                    ('eval_rewards', 'Average Reward', 'paper_fig_reward_all.png', 'Reward Comparison'),
                    ('eval_tasks', 'Completed Tasks', 'paper_fig_tasks_all.png', 'Throughput Comparison'),
                    ('eval_energy', 'Total Energy (J)', 'paper_fig_energy_all.png', 'Energy Consumption')
                ]

                for key, ylabel, filename, title in metrics:
                    if key not in a_data or not a_data[key]:
                        continue

                    data_map = a_data[key]

                    # 筛选存在的算法并排序
                    valid_names = [n for n in ORDER_LIST if n in data_map]
                    vals = [data_map[n] for n in valid_names]
                    colors = [COLOR_MAP.get(n, 'gray') for n in valid_names]
                    hatches = [HATCH_MAP.get(n, '') for n in valid_names]

                    plt.figure(figsize=(9, 6))  # 稍微宽一点容纳5个柱子
                    bars = plt.bar(valid_names, vals, color=colors, edgecolor='black', width=0.7, alpha=0.9)

                    # 应用纹理
                    for bar, hatch in zip(bars, hatches):
                        bar.set_hatch(hatch)

                    plt.ylabel(ylabel, fontweight='bold', fontsize=12)
                    # plt.title(title, fontweight='bold', fontsize=14)
                    plt.grid(True, axis='y', linestyle='--', alpha=0.5)

                    # 调整 Y 轴上限 (处理正负值)
                    max_val = max(vals) if vals else 1
                    min_val = min(vals) if vals else 0

                    # 如果有负数 (比如 Reward)，调整 ylim
                    if min_val < 0:
                        plt.ylim(min_val * 1.2, max_val * 1.2)
                        plt.axhline(0, color='black', linewidth=0.8)  # 加一条0轴线
                    else:
                        plt.ylim(0, max_val * 1.15)

                    # 旋转 X 轴标签防止重叠
                    plt.xticks(rotation=15)

                    # 标注数值 (智能处理负数位置)
                    for bar in bars:
                        height = bar.get_height()
                        if height > 100 or height < -100:
                            txt = f'{int(height)}'
                        else:
                            txt = f'{height:.1f}'
                        if '%' in ylabel: txt += '%'

                        # 文本位置：正数在上方，负数在下方
                        offset = max(abs(max_val), abs(min_val)) * 0.02
                        va = 'bottom' if height >= 0 else 'top'
                        y_pos = height + offset if height >= 0 else height - offset

                        plt.text(bar.get_x() + bar.get_width() / 2., y_pos,
                                 txt, ha='center', va=va, fontsize=11, fontweight='bold')

                    plt.tight_layout()
                    plt.savefig(filename, dpi=300)
                    print(f"  -> 生成 {filename}")

            else:
                print("❌ 未找到数据文件，请先运行子选项 4。")

            print("\n✅ 所有图表生成完毕！")
            # ==========================================
            # 实验 6: [三负载梯度训练] 批量训练
            # ==========================================
        elif sub_choice == '6':
            print("\n🚀 [实验6] 启动: 针对性三负载梯度批量训练")
            print("📊 变更: HighLoad 到达率调整为 (0, 1.5) | 针对性重训特定 DQN 模型")

            # 1. 定义负载配置 (HighLoad 已按需修改)
            load_profiles = [
                {"name": "LowLoad", "rate": (0, 0.5), "interval": 1, "desc": "低压"},
                {"name": "MedLoad", "rate": (0, 1), "interval": 1, "desc": "中压"},
                {"name": "HighLoad", "rate": (0, 1.5), "interval": 1, "desc": "高压 (已修改为 0-1.5)"}  #
            ]

            board_scenarios = [3, 5, 7, 10, 13]

            variants = [
                {'name': 'SLA-DDQN', 'mask': True, 'type': 'ddqn', 'dueling': True},
                {'name': 'Standard-DDQN', 'mask': False, 'type': 'ddqn', 'dueling': True},
                {'name': 'Standard-DQN', 'mask': False, 'type': 'dqn', 'dueling': False}
            ]

            for profile in load_profiles:
                for num_boards in board_scenarios:
                    # 动态调整轮数以确保收敛
                    episodes = 800 if num_boards <= 5 else (2000 if num_boards <= 10 else 3000)

                    for var in variants:
                        algo_name = var['name']
                        load_name = profile['name']

                        # --- 💡 针对性重训过滤逻辑 ---
                        should_train = False

                        # 需求1: LowLoad 下 DQN 的 7, 10, 13 板
                        if load_name == "LowLoad" and algo_name == "Standard-DQN" and num_boards in [7, 10, 13]:
                            should_train = True
                        # 需求2: MedLoad 下 DQN 的 10, 13 板
                        elif load_name == "MedLoad" and algo_name == "Standard-DQN" and num_boards in [10, 13]:
                            should_train = True
                        # 需求3: HighLoad 环境改变，全算法重训
                        elif load_name == "HighLoad":
                            should_train = True

                        if not should_train:
                            continue  # 跳过不需要重训的配置

                        save_name = f"exp3_scale_{num_boards}_{algo_name}_{load_name}"
                        full_path = f"saved_models/{save_name}_final.pt"

                        print(f"\n{'=' * 60}")
                        print(f"🔄 正在训练: {algo_name} @ {num_boards}板 [{load_name}]")
                        print(f"   负载率: {profile['rate']} | 目标路径: {full_path}")
                        print(f"{'=' * 60}")

                        # 构造实验配置
                        config = ExperimentConfig(
                            num_boards=num_boards, num_servers=1, wireless_ratio=1.0,
                            episodes=episodes, max_steps=500, time_step=5.0,
                            initial_task_count=5,
                            task_arrival_rate=profile['rate'],
                            task_allocation_interval=profile['interval'],
                            alpha_delay=1.0, alpha_energy=0.5,
                            tardiness_penalty=60.0,
                            use_action_mask=var['mask'],
                            save_path=f"saved_models/{save_name}"
                        )

                        env = TaskSchedulingEnv(config=config)
                        device_names = [d.name for d in env.devices]

                        # 初始化智能体 [cite: 22, 23, 52]
                        if var['type'] == 'ddqn':
                            agent = DDQNAgent(env.state_dim, env.action_dim, device_names, dueling=var['dueling'])
                        else:
                            agent = DQNAgent(env.state_dim, env.action_dim, device_names, dueling=var['dueling'])

                        # 执行训练
                        history = train_rl_agent(agent, env, config, algo_name)
                        agent.save(full_path)
                        save_experiment_data(f"exp3_log_{num_boards}_{algo_name}_{load_name}.json", history)

            print("\n🎉 针对性重训任务已全部完成！现在可以使用选项 7-7 重新生成对比图。")
        elif sub_choice == '7':
            print("\n🚀 [实验7] 启动: 增强版三负载全指标对比图 (含 Greedy-Load & Random)...")

            # 1. 配置负载与场景
            load_profiles = [
                {"name": "LowLoad", "rate": (0, 0.5), "interval": 1, "title": "低负载场景"},
                {"name": "MedLoad", "rate": (0, 1), "interval": 1, "title": "中负载场景"},
                {"name": "HighLoad", "rate": (1, 2), "interval": 1, "title": "高负载场景"}
            ]
            board_scenarios = [3, 5, 7, 10, 13]

            rl_variants = [
                {'name': 'SLA-DDQN', 'mask': True, 'type': 'ddqn', 'color': '#D62728', 'marker': 'o',
                 'label': 'SLA-DDQN (本文)'},
                {'name': 'Standard-DDQN', 'mask': False, 'type': 'ddqn', 'color': '#1F77B4', 'marker': 's',
                 'label': 'Dueling DDQN'},
                {'name': 'Standard-DQN', 'mask': False, 'type': 'dqn', 'color': '#7F7F7F', 'marker': '^',
                 'label': 'DQN'}
            ]

            baseline_variants = [
                {'name': 'Greedy-Load', 'agent_class': LoadBalancingScheduler, 'color': '#2ca02c', 'marker': 'x',
                 'label': '贪婪负载'},
                {'name': 'Random', 'agent_class': RandomScheduler, 'color': '#ff7f0e', 'marker': '*',
                 'label': '随机调度'}
            ]

            all_algos = rl_variants + baseline_variants
            metrics = [
                ('SLA Violation', '平均SLA违约率 (%)'),
                ('Reward', '平均奖励'),
                ('Latency', '平均时延 (s)'),
                ('Energy', '平均能耗 (J)'),
                ('Completed Tasks', '平均完成任务数')
            ]

            results = {m[0]: {lp['name']: {v['name']: [] for v in all_algos} for lp in load_profiles} for m in metrics}

            # ========================================================
            # 2. 数据采集核心循环 (严格对齐，确保全部采集完再绘图)
            # ========================================================
            for profile in load_profiles:
                load_name = profile['name']
                print(f"\n📂 正在分析场景: {profile['title']} ...")

                for num_boards in board_scenarios:
                    env_config = ExperimentConfig(
                        num_boards=num_boards, max_steps=500, wireless_ratio=1.0,
                        task_arrival_rate=profile['rate'], task_allocation_interval=profile['interval'],
                        alpha_delay=1.0, alpha_energy=0.5, tardiness_penalty=60.0
                    )
                    env = TaskSchedulingEnv(config=env_config)

                    # --- A. 评估 RL ---
                    for var in rl_variants:
                        algo_name = var['name']
                        model_path = f"saved_models3/exp3_scale_{num_boards}_{algo_name}_{load_name}_final.pt"

                        if os.path.exists(model_path):
                            agent = (DDQNAgent(env.state_dim, env.action_dim) if var['type'] == 'ddqn'
                                     else DQNAgent(env.state_dim, env.action_dim, dueling=False))
                            agent.load(model_path)
                            env.use_action_mask = var['mask']
                            res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='rl')
                        else:
                            res = {m: 0 for m in
                                   ['sla_violation_rate', 'episode_rewards', 'avg_wait_times', 'total_energy',
                                    'completed_tasks']}

                        results['SLA Violation'][load_name][algo_name].append(np.mean(res['sla_violation_rate']))
                        results['Reward'][load_name][algo_name].append(np.mean(res['episode_rewards']))
                        results['Latency'][load_name][algo_name].append(np.mean(res['avg_wait_times']))
                        results['Energy'][load_name][algo_name].append(np.mean(res['total_energy']))
                        results['Completed Tasks'][load_name][algo_name].append(np.mean(res['completed_tasks']))

                    # --- B. 评估 Baseline ---
                    for var in baseline_variants:
                        algo_name = var['name']
                        agent = var['agent_class'](env.action_dim)
                        res = evaluate_algorithm(agent, env, episodes=20, algorithm_type='baseline')

                        results['SLA Violation'][load_name][algo_name].append(np.mean(res['sla_violation_rate']))
                        results['Reward'][load_name][algo_name].append(np.mean(res['episode_rewards']))
                        results['Latency'][load_name][algo_name].append(np.mean(res['avg_wait_times']))
                        results['Energy'][load_name][algo_name].append(np.mean(res['total_energy']))
                        results['Completed Tasks'][load_name][algo_name].append(np.mean(res['completed_tasks']))

            # ========================================================
            # 3. 绘图逻辑 (生成 15 张图) - 与上方的数据采集平级
            # ========================================================
            import platform
            import os
            import matplotlib.font_manager as fm
            import matplotlib.pyplot as plt

            plt.style.use('default')

            # --- 彻底解决中文方块与字体问题 ---
            # 直接配置宋体(SimSun)兜底，宋体自带标准的衬线体英文和数字，符合学术规范
            plt.rcParams['font.family'] = 'serif'
            plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun', 'SimHei']
            plt.rcParams['axes.unicode_minus'] = False

            # 坐标轴刻度朝内设置 (学术期刊标准)
            plt.rcParams['xtick.direction'] = 'in'
            plt.rcParams['ytick.direction'] = 'in'
            plt.rcParams['xtick.top'] = True
            plt.rcParams['ytick.right'] = True

            for profile in load_profiles:
                load_name = profile['name']
                for metric_key, metric_label in metrics:

                    # 设定尺寸 6 x 4.5 适配 Word 横向并排放置2张
                    plt.figure(figsize=(6, 4.5))

                    for var in all_algos:
                        algo_name = var['name']
                        algo_label = var['label']
                        y_data = results[metric_key][load_name][algo_name]

                        # 绘图线段
                        plt.plot(board_scenarios, y_data, label=algo_label,
                                 color=var['color'], marker=var['marker'],
                                 linewidth=2.5, markersize=8, markeredgecolor='black',
                                 linestyle='-' if '本文' in algo_label or '贪婪' in algo_label else '--')

                        # 只在本文算法 (SLA-DDQN) 上标数值
                        if algo_name == 'SLA-DDQN':
                            for x, y in zip(board_scenarios, y_data):
                                plt.text(x, y + (max(y_data) * 0.02 if max(y_data) > 0 else 1),
                                         f"{y:.1f}%" if 'Violation' in metric_key else f"{y:.1f}",
                                         ha='center', va='bottom', fontsize=12, fontweight='bold', color=var['color'])

                    # 放大所有字号确保清晰
                    plt.xlabel('异构节点数量', fontsize=14, fontweight='bold')
                    plt.ylabel(metric_label, fontsize=14, fontweight='bold')

                    # 生成标题
                    short_metric_name = metric_label.replace("平均", "").split(" (")[0]
                    plt.title(f'{profile["title"]}下的{short_metric_name}对比', fontsize=16, fontweight='bold')

                    plt.grid(True, linestyle='--', alpha=0.5)
                    plt.xticks(board_scenarios, fontsize=12)
                    plt.yticks(fontsize=12)

                    # 调整图例大小和列数，防止遮挡
                    plt.legend(loc='best', frameon=True, edgecolor='black', fontsize=11, ncol=2)

                    if metric_key == 'SLA Violation':
                        plt.ylim(-2, 105)

                    plt.tight_layout()
                    filename = f"paper_fig_{load_name}_{metric_key.replace(' ', '_')}.png"
                    plt.savefig(filename, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"  ✅ 图像已保存: {filename}")

        elif sub_choice == '8':
                # 这个 elif 必须在 choice == '7' 的大块里面！
                run_channel_sensitivity_experiment()
        elif sub_choice == '9':
            run_priority_analysis_experiment()
        elif sub_choice == '10':
            run_complexity_overhead_experiment()
    elif choice == '9':
        # --- 论文核心实验一 & 实验二 (7块开发板基准) ---
        print("\n" + "=" * 60)
        print("🧪 启动论文核心实验 [7节点基准场景]")
        print("1. 实验一: 学习收敛性对比 (权重默认为 1.0 和 0.5)")
        print("2. 实验二: 多目标权重灵敏度分析 (1,0.5), (1,1), (0.5,1)")
        print("=" * 60)

        # 统一基础配置 (7板1服)
        base_config = ExperimentConfig(
            num_boards=7, num_servers=1, wireless_ratio=1.0,
            episodes=1000, max_steps=500,
            tardiness_penalty=60.0,
            save_path="saved_models/paper_exp"
        )

        # ==========================================
        # 实验一: 学习收敛性对比 (权重 1, 0.5)
        # ==========================================
        print("\n🚀 正在运行 [实验一: 收敛性对比]...")
        conv_variants = [
            {'name': 'SLA-DDQN (Ours)', 'type': 'ddqn', 'mask': True, 'color': '#d62728'},
            {'name': 'Standard-DDQN', 'type': 'ddqn', 'mask': False, 'color': '#1f77b4'},
            {'name': 'Standard-DQN', 'type': 'dqn', 'mask': False, 'color': '#7f7f7f'}
        ]

        plot_data = {}

        for var in conv_variants:
            print(f">> 正在训练 {var['name']} ...")
            env = TaskSchedulingEnv(config=base_config)
            env.use_action_mask = var['mask']

            if var['type'] == 'ddqn':
                agent = DDQNAgent(env.state_dim, env.action_dim, [d.name for d in env.devices])
            else:
                agent = DQNAgent(env.state_dim, env.action_dim, [d.name for d in env.devices])

            # 训练智能体
            history = train_rl_agent(agent, env, base_config, var['name'])
            plot_data[var['name']] = history

            # ✅ 新增：保存模型文件 (.pt)，供选项 10 调用
            model_save_path = f"saved_models/paper_exp_{var['name'].replace(' ', '_')}_final.pt"
            agent.save(model_save_path)

            # 保存原始 JSON 数据
            save_experiment_data(f"raw_log_exp1_{var['name'].replace(' ', '_')}.json", history)

        # ==========================================
        # 实验二: 奖励权重影响分析 (使用 SLA-DDQN)
        # ==========================================
        print("\n🚀 正在运行 [实验二: 权重灵敏度分析]...")
        weight_settings = [
            {'delay': 1.0, 'energy': 0.5, 'label': '(1, 0.5)'},
            {'delay': 1.0, 'energy': 1.0, 'label': '(1, 1)'},
            {'delay': 0.5, 'energy': 1.0, 'label': '(0.5, 1)'}
        ]
        weight_results = {'labels': [], 'Latency': [], 'Energy': [], 'Reward': [], 'SLA': []}

        for ws in weight_settings:
            print(f">> 测试权重配置: {ws['label']} ...")
            config = base_config
            config.alpha_delay = ws['delay']
            config.alpha_energy = ws['energy']
            config.use_action_mask = True

            env = TaskSchedulingEnv(config=config)
            agent = DDQNAgent(env.state_dim, env.action_dim, [d.name for d in env.devices])

            train_rl_agent(agent, env, config, f"Weight_{ws['label']}")

            # ✅ 新增：保存不同权重的模型（可选）
            weight_model_path = f"saved_models/paper_exp_weight_{ws['label'].replace(' ', '')}_final.pt"
            agent.save(weight_model_path)

            res = evaluate_algorithm(agent, env, episodes=30, algorithm_type='rl')

            weight_results['labels'].append(ws['label'])
            weight_results['Latency'].append(np.mean(res['avg_wait_times']))
            weight_results['Energy'].append(np.mean(res['total_energy']))
            weight_results['Reward'].append(np.mean(res['episode_rewards']))
            weight_results['SLA'].append(np.mean(res['sla_violation_rate']))

        save_experiment_data("raw_log_exp2_weights.json", weight_results)

        # ==========================================
        # 🎨 学术绘图 (Academic Style)
        # ==========================================
        print("\n📊 正在生成学术折线图...")
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']

        fig, ax1 = plt.subplots(figsize=(10, 6))
        window = 50  # 平滑窗口

        for var in conv_variants:
            name = var['name']
            rewards = plot_data[name]['episode_rewards']
            smoothed = pd.Series(rewards).rolling(window=window).mean()

            ax1.plot(smoothed, label=name, color=var['color'], linewidth=2.5)

        ax1.set_title('Learning Convergence Analysis (7-Node Scale)', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Training Episodes', fontsize=14)
        ax1.set_ylabel('Average Cumulative Reward', fontsize=14)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend(loc='lower right', fontsize=12, frameon=True, edgecolor='black')

        plt.tight_layout()
        plt.savefig('paper_fig_exp1_convergence.png', dpi=300)
        print("\n✅ 实验完成！图片已保存为 paper_fig_exp1_convergence.png")
        print("💾 所有的原始 JSON 数据已在 experiment_results 文件夹中生成。")

    elif choice == '10':
        # --- 实验三: 强化学习模型与传统算法全维度对比 ---
        print("\n" + "=" * 60)
        print("📊 启动实验三: 强化学习与传统算法全维度对比 (7节点基准)")
        print("=" * 60)

        # 1. 基础实验配置
        config = ExperimentConfig(
            num_boards=7, num_servers=1, wireless_ratio=1.0,
            episodes=50,  # 评估 50 轮以获得稳定的统计数据
            max_steps=500,
            tardiness_penalty=60.0,
            save_path="saved_models/paper_exp"
        )
        env = TaskSchedulingEnv(config=config)

        # 2. 定义待评估的算法列表
        # 注意：这里会尝试加载实验一保存的模型文件
        algorithms = [
            {'name': 'SLA-DDQN (Ours)', 'type': 'rl', 'mask': True, 'model_name': 'paper_exp_SLA-DDQN_(Ours)_final.pt'},
            {'name': 'Standard-DDQN', 'type': 'rl', 'mask': False, 'model_name': 'paper_exp_Standard-DDQN_final.pt'},
            {'name': 'Standard-DQN', 'type': 'rl', 'mask': False, 'model_name': 'paper_exp_Standard-DQN_final.pt'},
            {'name': 'Greedy-Load', 'type': 'baseline', 'agent': LoadBalancingScheduler(env.action_dim)},
            {'name': 'Round Robin', 'type': 'baseline', 'agent': RoundRobinScheduler(env.action_dim)},
            {'name': 'Random', 'type': 'baseline', 'agent': RandomScheduler(env.action_dim)}
        ]

        # 3. 运行评估并收集指标
        comparison_results = {
            'Algorithm': [], 'Reward': [], 'Latency': [], 'Energy': [], 'SLA Violation (%)': [], 'Throughput': []
        }

        for algo in algorithms:
            print(f"\n>> 正在评估: {algo['name']} ...")

            if algo['type'] == 'rl':
                # 加载训练好的模型
                model_path = f"saved_models/{algo['model_name']}"
                if not os.path.exists(model_path):
                    print(f"   ⚠️ 警告: 未找到模型文件 {model_path}，请先运行选项 9。")
                    continue

                # 初始化 Agent 并加载权重
                # 注意：这里简单判断一下是否为 DQN 或 DDQN
                if 'DQN' in algo['name']:
                    agent = DQNAgent(env.state_dim, env.action_dim)
                else:
                    agent = DDQNAgent(env.state_dim, env.action_dim)
                agent.load(model_path)
                env.use_action_mask = algo['mask']
                res = evaluate_algorithm(agent, env, episodes=config.episodes, algorithm_type='rl')
            else:
                # 评估传统算法
                res = evaluate_algorithm(algo['agent'], env, episodes=config.episodes, algorithm_type='baseline')

            # 存储均值结果
            comparison_results['Algorithm'].append(algo['name'])
            comparison_results['Reward'].append(np.mean(res['episode_rewards']))
            comparison_results['Latency'].append(np.mean(res['avg_wait_times']))
            comparison_results['Energy'].append(np.mean(res['total_energy']))
            comparison_results['SLA Violation (%)'].append(np.mean(res['sla_violation_rate']))
            comparison_results['Throughput'].append(np.mean(res['completed_tasks']))

        # 4. 保存详细日志
        save_experiment_data("paper_exp3_comparison_results.json", comparison_results)

        # 5. 学术风格可视化绘图
        print("\n🎨 正在生成全维度性能对比图...")
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']

        metrics_to_plot = [
            ('Reward', 'Average Cumulative Reward', 'Higher is better'),
            ('SLA Violation (%)', 'SLA Violation Rate (%)', 'Lower is better'),
            ('Latency', 'Average Task Latency (s)', 'Lower is better'),
            ('Energy', 'Total System Energy (J)', 'Lower is better')
        ]

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes = axes.flatten()

        # 定义统一的算法颜色，突出展示 SLA-DDQN (Ours)
        colors = ['#d62728', '#1f77b4', '#7f7f7f', '#2ca02c', '#ff7f0e', '#9467bd']

        for i, (key, ylabel, note) in enumerate(metrics_to_plot):
            ax = axes[i]
            data = comparison_results[key]
            names = comparison_results['Algorithm']

            bars = ax.bar(names, data, color=colors[:len(names)], edgecolor='black', alpha=0.85)
            ax.set_title(f'{key} ({note})', fontsize=14, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_xticklabels(names, rotation=20, ha='right')
            ax.grid(True, axis='y', linestyle='--', alpha=0.5)

            # 在柱状图上方标注数值
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + (max(data) * 0.01),
                        f'{height:.2f}' if key != 'Energy' else f'{int(height)}',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('paper_fig_exp3_full_comparison.png', dpi=300)
        print("\n✅ 实验三完成！")
        print("   🖼️ 对比图已保存: paper_fig_exp3_full_comparison.png")
        print("   📄 详细数值日志: experiment_results/paper_exp3_comparison_results.json")
    elif choice == '11':
        run_7board_ultimate_comparison()
    elif choice == '12':
        run_ablation_study()
    elif choice == '13':
        run_multiseed_validation()
    elif choice == '14':
        run_channel_sensitivity_with_variance()
    else:
        print("❌ 无效选项")
        print("\n" + "=" * 80)
        print("程序结束")
        print("=" * 80)

if __name__ == "__main__":
    main()  # ✅ 只保留一次

