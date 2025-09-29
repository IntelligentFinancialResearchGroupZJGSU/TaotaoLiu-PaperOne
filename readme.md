# DLCDRL: A Dynamic LightGBM and Convolutional Deep Reinforcement Learning for Adaptive Portfolio Management

#### Authors: Taotao Liu (24020100066@pop.zjgsu.edu.cn)  
#### [Project Website](https://github.com/username/portfolio-drl)  

---

## 📖 Overview

This repository contains the implementation of a **Deep Reinforcement Learning (DRL)** framework for **portfolio optimization and asset allocation**.  
The project investigates how reinforcement learning agents can dynamically adjust investment portfolios under different market conditions, balancing risk and return.  

Key contributions:
- Design of a custom financial trading environment based on historical asset data  
- Integration of DRL algorithms (PPO, A2C, DDPG, SAC) for portfolio rebalancing  
- Evaluation using **cumulative return, Sharpe ratio, max drawdown** and other financial metrics  
- Comparative experiments with traditional baselines  


---

## ⚙️ Requirements

- Python 3.10+  
- Dependencies (see `requirements.txt`):  
  - TensorFlow 2.15.0 / PyTorch 2.8.0  
  - Stable-Baselines3 2.6.0  
  - Gym / Gymnasium  
  - Pandas, Numpy, Scikit-learn, Scipy  
  - Matplotlib  

Install with:
```bash
pip install -r requirements.txt


