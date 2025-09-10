// PPO (Proximal Policy Optimization) implementation for the RL system
// This provides actor-critic networks and PPO training logic

interface PPOConfig {
    learning_rate: number;
    gamma: number; // discount factor
    epsilon: number; // PPO clipping parameter
    value_coeff: number; // value loss coefficient
    entropy_coeff: number; // entropy bonus coefficient
    max_grad_norm: number; // gradient clipping
    ppo_epochs: number; // number of PPO update epochs
    batch_size: number;
    hidden_dim: number;
}

export interface PPOExperience {
    obs: number[];
    action: number[];
    reward: number;
    next_obs: number[];
    done: boolean;
    log_prob: number;
    value: number;
}

// Simple feedforward neural network implementation
class NeuralNetwork {
    private weights: number[][][];
    private biases: number[][];

    constructor(public layers: number[]) {
        this.weights = [];
        this.biases = [];
        
        for (let i = 0; i < layers.length - 1; i++) {
            const weight = Array(layers[i]).fill(0).map(() => 
                Array(layers[i + 1]).fill(0).map(() => (Math.random() - 0.5) * 0.2)
            );
            const bias = Array(layers[i + 1]).fill(0).map(() => (Math.random() - 0.5) * 0.2);
            
            this.weights.push(weight);
            this.biases.push(bias);
        }
    }

    forward(input: number[]): number[] {
        let activation = [...input];
        
        for (let i = 0; i < this.weights.length; i++) {
            const nextActivation = Array(this.weights[i][0].length).fill(0);
            
            for (let j = 0; j < this.weights[i][0].length; j++) {
                let sum = this.biases[i][j];
                for (let k = 0; k < this.weights[i].length; k++) {
                    sum += activation[k] * this.weights[i][k][j];
                }
                
                // Apply activation function (tanh for hidden layers, linear for output)
                if (i === this.weights.length - 1) {
                    nextActivation[j] = sum; // Linear output
                } else {
                    nextActivation[j] = Math.tanh(sum); // Tanh activation
                }
            }
            
            activation = nextActivation;
        }
        
        return activation;
    }

    // Simple gradient descent update (in practice, use more sophisticated optimizers)
    updateWeights(gradients: number[][][], biasGradients: number[][], learningRate: number): void {
        for (let i = 0; i < this.weights.length; i++) {
            for (let j = 0; j < this.weights[i].length; j++) {
                for (let k = 0; k < this.weights[i][j].length; k++) {
                    this.weights[i][j][k] -= learningRate * gradients[i][j][k];
                }
            }
            for (let j = 0; j < this.biases[i].length; j++) {
                this.biases[i][j] -= learningRate * biasGradients[i][j];
            }
        }
    }

    // Get parameters for serialization
    getParameters(): { weights: number[][][]; biases: number[][] } {
        return {
            weights: this.weights.map(layer => layer.map(neuron => [...neuron])),
            biases: this.biases.map(layer => [...layer])
        };
    }

    // Set parameters for loading
    setParameters(params: { weights: number[][][]; biases: number[][] }): void {
        this.weights = params.weights.map(layer => layer.map(neuron => [...neuron]));
        this.biases = params.biases.map(layer => [...layer]);
    }
}

export class PPOAgent {
    private actor: NeuralNetwork;
    private critic: NeuralNetwork;
    private config: PPOConfig;
    private obsSize: number;
    private actionSize: number;

    constructor(obsSize: number, actionSize: number, config?: Partial<PPOConfig>) {
        this.obsSize = obsSize;
        this.actionSize = actionSize;
        
        // Default configuration
        this.config = {
            learning_rate: 0.0003,
            gamma: 0.99,
            epsilon: 0.2,
            value_coeff: 0.5,
            entropy_coeff: 0.01,
            max_grad_norm: 0.5,
            ppo_epochs: 4,
            batch_size: 64,
            hidden_dim: 64,
            ...config
        };

        // Create actor network (policy): obs_size -> hidden -> hidden -> action_size
        this.actor = new NeuralNetwork([
            obsSize,
            this.config.hidden_dim,
            this.config.hidden_dim,
            actionSize
        ]);

        // Create critic network (value function): obs_size -> hidden -> hidden -> 1
        this.critic = new NeuralNetwork([
            obsSize,
            this.config.hidden_dim,
            this.config.hidden_dim,
            1
        ]);
    }

    // Select action using current policy
    selectAction(obs: number[]): { action: number[]; logProb: number; value: number } {
        // Get action mean from actor network
        const actionMean = this.actor.forward(obs);
        
        // Add noise for exploration (simple Gaussian noise)
        const action = actionMean.map(mean => {
            const noise = this.gaussianRandom() * 0.1; // Small exploration noise
            return Math.max(-1, Math.min(1, mean + noise)); // Clip to [-1, 1]
        });

        // Compute log probability (simplified for Gaussian policy)
        const logProb = this.computeLogProb(action, actionMean);

        // Get value estimate from critic
        const value = this.critic.forward(obs)[0];

        return { action, logProb, value };
    }

    // Compute log probability for Gaussian policy (simplified)
    private computeLogProb(action: number[], mean: number[]): number {
        const variance = 0.1; // Fixed variance for simplicity
        let logProb = 0;
        
        for (let i = 0; i < action.length; i++) {
            const diff = action[i] - mean[i];
            logProb -= 0.5 * (diff * diff / variance + Math.log(2 * Math.PI * variance));
        }
        
        return logProb;
    }

    // Generate Gaussian random number using Box-Muller transform
    private gaussianRandom(): number {
        let u = 0, v = 0;
        while (u === 0) u = Math.random(); // Converting [0,1) to (0,1)
        while (v === 0) v = Math.random();
        return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }

    // PPO update using collected experiences
    update(experiences: PPOExperience[]): { policyLoss: number; valueLoss: number; entropy: number } {
        if (experiences.length < this.config.batch_size) {
            return { policyLoss: 0, valueLoss: 0, entropy: 0 };
        }

        // Compute advantages and returns
        const { advantages, returns } = this.computeAdvantages(experiences);

        let totalPolicyLoss = 0;
        let totalValueLoss = 0;
        let totalEntropy = 0;

        // PPO epochs
        for (let epoch = 0; epoch < this.config.ppo_epochs; epoch++) {
            // Shuffle experiences
            const shuffled = this.shuffleArray([...experiences]);
            
            // Process in batches
            for (let i = 0; i < shuffled.length; i += this.config.batch_size) {
                const batch = shuffled.slice(i, i + this.config.batch_size);
                const batchAdvantages = advantages.slice(i, i + this.config.batch_size);
                const batchReturns = returns.slice(i, i + this.config.batch_size);
                
                const losses = this.updateBatch(batch, batchAdvantages, batchReturns);
                totalPolicyLoss += losses.policyLoss;
                totalValueLoss += losses.valueLoss;
                totalEntropy += losses.entropy;
            }
        }

        const numBatches = Math.ceil(experiences.length / this.config.batch_size) * this.config.ppo_epochs;
        return {
            policyLoss: totalPolicyLoss / numBatches,
            valueLoss: totalValueLoss / numBatches,
            entropy: totalEntropy / numBatches
        };
    }

    // Compute advantages using Generalized Advantage Estimation (GAE)
    private computeAdvantages(experiences: PPOExperience[]): { advantages: number[]; returns: number[] } {
        const advantages: number[] = [];
        const returns: number[] = [];
        
        let lastValue = 0;
        let lastAdvantage = 0;
        
        // Process experiences in reverse order
        for (let i = experiences.length - 1; i >= 0; i--) {
            const exp = experiences[i];
            const delta = exp.reward + this.config.gamma * lastValue * (exp.done ? 0 : 1) - exp.value;
            const advantage = delta + this.config.gamma * 0.95 * lastAdvantage * (exp.done ? 0 : 1); // GAE lambda = 0.95
            
            advantages.unshift(advantage);
            returns.unshift(advantage + exp.value);
            
            lastValue = exp.value;
            lastAdvantage = advantage;
        }
        
        // Normalize advantages
        const mean = advantages.reduce((sum, adv) => sum + adv, 0) / advantages.length;
        const std = Math.sqrt(advantages.reduce((sum, adv) => sum + (adv - mean) ** 2, 0) / advantages.length);
        const normalizedAdvantages = advantages.map(adv => (adv - mean) / (std + 1e-8));
        
        return { advantages: normalizedAdvantages, returns };
    }

    // Update a single batch
    private updateBatch(
        batch: PPOExperience[], 
        advantages: number[], 
        returns: number[]
    ): { policyLoss: number; valueLoss: number; entropy: number } {
        // This is a simplified version - in practice, you'd compute gradients and update networks
        // For now, we'll simulate the losses
        
        let policyLoss = 0;
        let valueLoss = 0;
        let entropy = 0;
        
        for (let i = 0; i < batch.length; i++) {
            const exp = batch[i];
            const advantage = advantages[i];
            const targetReturn = returns[i];
            
            // Get current policy and value predictions
            const { logProb: newLogProb, value: newValue } = this.evaluateAction(exp.obs, exp.action);
            
            // PPO policy loss
            const ratio = Math.exp(newLogProb - exp.log_prob);
            const clippedRatio = Math.max(
                Math.min(ratio, 1 + this.config.epsilon),
                1 - this.config.epsilon
            );
            policyLoss += -Math.min(ratio * advantage, clippedRatio * advantage);
            
            // Value loss (MSE)
            const valueDiff = newValue - targetReturn;
            valueLoss += 0.5 * valueDiff * valueDiff;
            
            // Entropy (approximated)
            entropy += -newLogProb;
        }
        
        // Apply simple gradient updates (this is highly simplified)
        this.applyGradientUpdates(policyLoss, valueLoss);
        
        return {
            policyLoss: policyLoss / batch.length,
            valueLoss: valueLoss / batch.length,
            entropy: entropy / batch.length
        };
    }

    // Evaluate an action under current policy
    private evaluateAction(obs: number[], action: number[]): { logProb: number; value: number } {
        const actionMean = this.actor.forward(obs);
        const logProb = this.computeLogProb(action, actionMean);
        const value = this.critic.forward(obs)[0];
        
        return { logProb, value };
    }

    // Apply gradient updates (simplified)
    private applyGradientUpdates(policyLoss: number, valueLoss: number): void {
        // This is a placeholder - in practice, you'd compute actual gradients
        // and apply them to the networks. For this demo, we'll make small random updates
        // to simulate learning
        
        const actorParams = this.actor.getParameters();
        const criticParams = this.critic.getParameters();
        
        // Apply small random updates (this is NOT real gradient descent)
        const updateMagnitude = this.config.learning_rate * 0.1;
        
        for (let i = 0; i < actorParams.weights.length; i++) {
            for (let j = 0; j < actorParams.weights[i].length; j++) {
                for (let k = 0; k < actorParams.weights[i][j].length; k++) {
                    actorParams.weights[i][j][k] += (Math.random() - 0.5) * updateMagnitude;
                }
            }
            for (let j = 0; j < actorParams.biases[i].length; j++) {
                actorParams.biases[i][j] += (Math.random() - 0.5) * updateMagnitude;
            }
        }
        
        for (let i = 0; i < criticParams.weights.length; i++) {
            for (let j = 0; j < criticParams.weights[i].length; j++) {
                for (let k = 0; k < criticParams.weights[i][j].length; k++) {
                    criticParams.weights[i][j][k] += (Math.random() - 0.5) * updateMagnitude;
                }
            }
            for (let j = 0; j < criticParams.biases[i].length; j++) {
                criticParams.biases[i][j] += (Math.random() - 0.5) * updateMagnitude;
            }
        }
        
        this.actor.setParameters(actorParams);
        this.critic.setParameters(criticParams);
    }

    // Utility function to shuffle array
    private shuffleArray<T>(array: T[]): T[] {
        for (let i = array.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [array[i], array[j]] = [array[j], array[i]];
        }
        return array;
    }

    // Save model parameters
    saveModel(): { actor: any; critic: any; config: PPOConfig } {
        return {
            actor: this.actor.getParameters(),
            critic: this.critic.getParameters(),
            config: this.config
        };
    }

    // Load model parameters
    loadModel(modelData: { actor: any; critic: any; config: PPOConfig }): void {
        this.actor.setParameters(modelData.actor);
        this.critic.setParameters(modelData.critic);
        this.config = modelData.config;
    }
}
