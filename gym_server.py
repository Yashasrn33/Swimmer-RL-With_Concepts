#!/usr/bin/env python3
"""
Gymnasium Environment Server
Keeps environment instances alive to prevent flickering
Communicates via stdin/stdout with JSON messages
"""

import gymnasium as gym
import numpy as np
import json
import sys
import traceback

class GymServer:
    def __init__(self):
        self.environments = {}  # episode_id -> env instance
        
    def create_environment(self, episode_id, env_name, render_mode="rgb_array"):
        """Create a new environment instance"""
        try:
            if episode_id in self.environments:
                self.environments[episode_id].close()
            
            env = gym.make(env_name, render_mode=render_mode)
            obs, info = env.reset()
            self.environments[episode_id] = env
            
            # Convert observation to list for JSON serialization
            obs_list = obs.tolist() if hasattr(obs, 'tolist') else list(obs)
            
            return {
                "success": True,
                "obs": obs_list,
                "action_space_shape": list(env.action_space.shape),
                "observation_space_shape": list(env.observation_space.shape)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    def step_environment(self, episode_id, action):
        """Step the environment"""
        try:
            if episode_id not in self.environments:
                return {"success": False, "error": "Environment not found"}
            
            env = self.environments[episode_id]
            action_array = np.array(action)
            obs, reward, terminated, truncated, info = env.step(action_array)
            done = terminated or truncated
            
            # Convert observation to list for JSON serialization
            obs_list = obs.tolist() if hasattr(obs, 'tolist') else list(obs)
            
            return {
                "success": True,
                "obs": obs_list,
                "reward": float(reward),
                "done": bool(done),
                "info": info
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    def reset_environment(self, episode_id):
        """Reset the environment"""
        try:
            if episode_id not in self.environments:
                return {"success": False, "error": "Environment not found"}
            
            env = self.environments[episode_id]
            obs, info = env.reset()
            
            # Convert observation to list for JSON serialization
            obs_list = obs.tolist() if hasattr(obs, 'tolist') else list(obs)
            
            return {
                "success": True,
                "obs": obs_list
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    def render_environment(self, episode_id):
        """Render the environment"""
        try:
            if episode_id not in self.environments:
                return {"success": False, "error": "Environment not found"}
            
            env = self.environments[episode_id]
            
            # Only render if the environment has human render mode
            if hasattr(env, 'render_mode') and env.render_mode == 'human':
                env.render()
                # Small delay to ensure smooth rendering
                import time
                time.sleep(0.01)  # 10ms delay for smoother display
            
            return {"success": True}
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    def close_environment(self, episode_id):
        """Close and remove environment"""
        try:
            if episode_id in self.environments:
                self.environments[episode_id].close()
                del self.environments[episode_id]
            return {"success": True}
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    def run(self):
        """Main server loop"""
        try:
            while True:
                line = sys.stdin.readline()
                if not line:
                    break
                
                try:
                    command = json.loads(line.strip())
                    action = command.get("action")
                    episode_id = command.get("episode_id")
                    
                    if action == "create":
                        result = self.create_environment(
                            episode_id, 
                            command.get("env_name"),
                            command.get("render_mode", "rgb_array")
                        )
                    elif action == "step":
                        result = self.step_environment(episode_id, command.get("action_data"))
                    elif action == "reset":
                        result = self.reset_environment(episode_id)
                    elif action == "render":
                        result = self.render_environment(episode_id)
                    elif action == "close":
                        result = self.close_environment(episode_id)
                    elif action == "exit":
                        break
                    else:
                        result = {"success": False, "error": f"Unknown action: {action}"}
                    
                    print(json.dumps(result))
                    sys.stdout.flush()
                    
                except json.JSONDecodeError as e:
                    result = {"success": False, "error": f"Invalid JSON: {e}"}
                    print(json.dumps(result))
                    sys.stdout.flush()
                    
        except KeyboardInterrupt:
            pass
        finally:
            # Clean up all environments
            for env in self.environments.values():
                try:
                    env.close()
                except:
                    pass

if __name__ == "__main__":
    server = GymServer()
    server.run()
