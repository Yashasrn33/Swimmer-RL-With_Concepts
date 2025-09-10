// Implementation of Agent concept for RL agents
import { PPOAgent, type PPOExperience } from "../engine/ppo.ts";

function uuid(): string {
    return crypto.randomUUID();
}

interface Agent {
    agent: string;
    model: string;
    policy_type: string;
    training: boolean;
    episode_count: number;
    total_reward: number;
}

interface Experience {
    experience: string;
    agent: string;
    obs: number[];
    action: number[];
    reward: number;
    next_obs: number[];
    done: boolean;
    log_prob?: number;
    value?: number;
}

export class AgentConcept {
    private agents: Map<string, Agent> = new Map();
    private experiences: Map<string, Experience> = new Map();
    private agentExperiences: Map<string, string[]> = new Map(); // agent_id -> experience_ids
    private ppoAgents: Map<string, PPOAgent> = new Map(); // agent_id -> PPO instance

    create({ agent, policy_type }: { agent: string; policy_type: string }): { agent: string } | { error: string } {
        try {
            if (this.agents.has(agent)) {
                return { error: "Agent already exists" };
            }

            const agentData: Agent = {
                agent,
                model: "", // Will be set when model is created
                policy_type,
                training: true,
                episode_count: 0,
                total_reward: 0,
            };

            this.agents.set(agent, agentData);
            this.agentExperiences.set(agent, []);

            // Create PPO agent if needed
            if (policy_type === "ppo") {
                // Swimmer-v5: obs_size=8, action_size=2
                const ppoAgent = new PPOAgent(8, 2);
                this.ppoAgents.set(agent, ppoAgent);
            }

            return { agent };
        } catch (error) {
            return { error: `Failed to create agent: ${error.message}` };
        }
    }

    select_action({ agent, obs }: { agent: string; obs: number[] }): { agent: string; action: number[]; log_prob?: number; value?: number } | { error: string } {
        try {
            const agentData = this.agents.get(agent);
            if (!agentData) {
                return { error: "Agent not found" };
            }

            let action: number[];
            let log_prob: number | undefined;
            let value: number | undefined;

            switch (agentData.policy_type) {
                case "random":
                    // Random action for Swimmer-v5 (2 continuous actions in [-1, 1])
                    action = Array.from({ length: 2 }, () => Math.random() * 2 - 1);
                    break;
                
                case "ppo":
                    const ppoAgent = this.ppoAgents.get(agent);
                    if (ppoAgent) {
                        const ppoResult = ppoAgent.selectAction(obs);
                        action = ppoResult.action;
                        log_prob = ppoResult.logProb;
                        value = ppoResult.value;
                    } else {
                        // Fallback to random if PPO agent not found
                        action = Array.from({ length: 2 }, () => Math.random() * 2 - 1);
                    }
                    break;

                default:
                    return { error: `Unknown policy type: ${agentData.policy_type}` };
            }

            return { agent, action, log_prob, value };
        } catch (error) {
            return { error: `Failed to select action: ${error.message}` };
        }
    }

    store_experience({ 
        agent, 
        obs, 
        action, 
        reward, 
        next_obs, 
        done,
        log_prob,
        value
    }: { 
        agent: string; 
        obs: number[]; 
        action: number[]; 
        reward: number; 
        next_obs: number[]; 
        done: boolean; 
        log_prob?: number;
        value?: number;
    }): { agent: string; experience: string } | { error: string } {
        try {
            const agentData = this.agents.get(agent);
            if (!agentData) {
                return { error: "Agent not found" };
            }

            const experienceId = uuid();
            const experience: Experience = {
                experience: experienceId,
                agent,
                obs: [...obs],
                action: [...action],
                reward,
                next_obs: [...next_obs],
                done,
                log_prob,
                value,
            };

            this.experiences.set(experienceId, experience);
            
            const agentExps = this.agentExperiences.get(agent) || [];
            agentExps.push(experienceId);
            this.agentExperiences.set(agent, agentExps);

            return { agent, experience: experienceId };
        } catch (error) {
            return { error: `Failed to store experience: ${error.message}` };
        }
    }

    update_policy({ agent }: { agent: string }): { agent: string; policy_loss?: number; value_loss?: number } | { error: string } {
        try {
            const agentData = this.agents.get(agent);
            if (!agentData) {
                return { error: "Agent not found" };
            }

            if (agentData.policy_type === "random") {
                // Random policy doesn't need updates
                return { agent };
            }

            if (agentData.policy_type === "ppo") {
                const ppoAgent = this.ppoAgents.get(agent);
                if (!ppoAgent) {
                    return { error: "PPO agent not found" };
                }

                // Get all experiences for this agent
                const experienceIds = this.agentExperiences.get(agent) || [];
                const experiences = experienceIds
                    .map(id => this.experiences.get(id))
                    .filter((exp): exp is Experience => exp !== undefined);

                // Convert to PPO experiences
                const ppoExperiences: PPOExperience[] = experiences
                    .filter(exp => exp.log_prob !== undefined && exp.value !== undefined)
                    .map(exp => ({
                        obs: exp.obs,
                        action: exp.action,
                        reward: exp.reward,
                        next_obs: exp.next_obs,
                        done: exp.done,
                        log_prob: exp.log_prob!,
                        value: exp.value!,
                    }));

                if (ppoExperiences.length > 0) {
                    const losses = ppoAgent.update(ppoExperiences);
                    return { 
                        agent, 
                        policy_loss: losses.policyLoss, 
                        value_loss: losses.valueLoss 
                    };
                }
            }

            return { agent };
        } catch (error) {
            return { error: `Failed to update policy: ${error.message}` };
        }
    }

    async save_model({ agent, path }: { agent: string; path: string }): Promise<{ agent: string } | { error: string }> {
        try {
            const agentData = this.agents.get(agent);
            if (!agentData) {
                return { error: "Agent not found" };
            }

            if (agentData.policy_type === "random") {
                // Random policy doesn't have a model to save
                return { agent };
            }

            if (agentData.policy_type === "ppo") {
                const ppoAgent = this.ppoAgents.get(agent);
                if (!ppoAgent) {
                    return { error: "PPO agent not found" };
                }

                const modelData = ppoAgent.saveModel();
                await Deno.writeTextFile(path, JSON.stringify(modelData, null, 2));
            }

            return { agent };
        } catch (error) {
            return { error: `Failed to save model: ${error.message}` };
        }
    }

    async load_model({ agent, path }: { agent: string; path: string }): Promise<{ agent: string } | { error: string }> {
        try {
            const agentData = this.agents.get(agent);
            if (!agentData) {
                return { error: "Agent not found" };
            }

            if (agentData.policy_type === "random") {
                // Random policy doesn't have a model to load
                return { agent };
            }

            if (agentData.policy_type === "ppo") {
                const ppoAgent = this.ppoAgents.get(agent);
                if (!ppoAgent) {
                    return { error: "PPO agent not found" };
                }

                const modelDataText = await Deno.readTextFile(path);
                const modelData = JSON.parse(modelDataText);
                ppoAgent.loadModel(modelData);
            }

            return { agent };
        } catch (error) {
            return { error: `Failed to load model: ${error.message}` };
        }
    }

    // Query functions
    _getAgent({ agent }: { agent: string }): Agent[] {
        const agentData = this.agents.get(agent);
        return agentData ? [agentData] : [];
    }

    _getExperiences({ agent }: { agent: string }): Experience[] {
        const experienceIds = this.agentExperiences.get(agent) || [];
        return experienceIds
            .map(id => this.experiences.get(id))
            .filter((exp): exp is Experience => exp !== undefined);
    }

    _getRecentExperiences({ agent, count }: { agent: string; count: number }): Experience[] {
        const experienceIds = this.agentExperiences.get(agent) || [];
        const recentIds = experienceIds.slice(-count);
        return recentIds
            .map(id => this.experiences.get(id))
            .filter((exp): exp is Experience => exp !== undefined);
    }
}
