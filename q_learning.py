#!/usr/bin/env python3
"""Q-learning for simple grid world."""
import random
class GridWorld:
    def __init__(self,size=5):
        self.size=size;self.goal=(size-1,size-1);self.walls={(1,1),(2,1),(3,1),(1,3)}
    def reset(self): self.pos=(0,0);return self.pos
    def step(self,action):
        moves={0:(0,1),1:(0,-1),2:(1,0),3:(-1,0)}
        dr,dc=moves[action];nr,nc=self.pos[0]+dr,self.pos[1]+dc
        if 0<=nr<self.size and 0<=nc<self.size and (nr,nc) not in self.walls:
            self.pos=(nr,nc)
        if self.pos==self.goal: return self.pos,1.0,True
        return self.pos,-0.01,False
class QLearning:
    def __init__(self,n_states,n_actions,lr=0.1,gamma=0.99,epsilon=0.1):
        self.Q={};self.lr=lr;self.gamma=gamma;self.epsilon=epsilon
        self.n_actions=n_actions
    def get_q(self,state,action): return self.Q.get((state,action),0.0)
    def choose_action(self,state):
        if random.random()<self.epsilon:
            return random.randint(0,self.n_actions-1)
        return max(range(self.n_actions),key=lambda a:self.get_q(state,a))
    def update(self,state,action,reward,next_state,done):
        best_next=max(self.get_q(next_state,a) for a in range(self.n_actions)) if not done else 0
        td=reward+self.gamma*best_next-self.get_q(state,action)
        self.Q[(state,action)]=self.get_q(state,action)+self.lr*td
def train(episodes=5000):
    env=GridWorld(5);agent=QLearning(25,4)
    rewards=[]
    for ep in range(episodes):
        state=env.reset();total=0
        for _ in range(100):
            action=agent.choose_action(state)
            next_state,reward,done=env.step(action)
            agent.update(state,action,reward,next_state,done)
            state=next_state;total+=reward
            if done: break
        rewards.append(total)
    return agent,rewards
if __name__=="__main__":
    random.seed(42);agent,rewards=train(2000)
    avg_last=sum(rewards[-100:])/100
    print(f"Q-learning: avg reward (last 100)={avg_last:.3f}")
    env=GridWorld(5);state=env.reset();path=[state]
    for _ in range(20):
        action=max(range(4),key=lambda a:agent.get_q(state,a))
        state,_,done=env.step(action);path.append(state)
        if done: break
    print(f"Optimal path: {path}")
    assert path[-1]==(4,4)
    print("Q-learning OK")
