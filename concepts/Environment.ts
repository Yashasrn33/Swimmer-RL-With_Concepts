// Implementation of Environment concept for Gymnasium Swimmer-v5

function uuid(): string {
    return crypto.randomUUID();
}

interface Episode {
    episode: string;
    environment: string;
    current_obs: number[];
    total_reward: number;
    step_count: number;
    done: boolean;
    render_mode: string;
    gym_env?: any; // Gymnasium environment instance
}

export class EnvironmentConcept {
    private episodes: Map<string, Episode> = new Map();
    private gymProcess: Deno.ChildProcess | null = null;
    private gymProcessStdin: WritableStreamDefaultWriter<Uint8Array> | null = null;
    private gymProcessStdout: ReadableStreamDefaultReader<Uint8Array> | null = null;

    private async ensureGymServer(): Promise<boolean> {
        if (this.gymProcess && this.gymProcessStdin && this.gymProcessStdout) {
            return true; // Already running
        }

        try {
            // Start the gym server
            const command = new Deno.Command("python3", {
                args: ["gym_server.py"],
                stdin: "piped",
                stdout: "piped",
                stderr: "piped",
            });

            this.gymProcess = command.spawn();
            this.gymProcessStdin = this.gymProcess.stdin.getWriter();
            this.gymProcessStdout = this.gymProcess.stdout.getReader();

            return true;
        } catch (error) {
            console.error("Failed to start gym server:", error);
            return false;
        }
    }

    private async sendCommand(command: any): Promise<any> {
        if (!this.gymProcessStdin || !this.gymProcessStdout) {
            throw new Error("Gym server not initialized");
        }

        // Send command
        const commandStr = JSON.stringify(command) + "\n";
        const encoder = new TextEncoder();
        await this.gymProcessStdin.write(encoder.encode(commandStr));

        // Read response
        const { value } = await this.gymProcessStdout.read();
        if (!value) {
            throw new Error("No response from gym server");
        }

        const decoder = new TextDecoder();
        const responseStr = decoder.decode(value);
        return JSON.parse(responseStr.trim());
    }

    async create({ environment, render_mode = "rgb_array" }: { environment: string; render_mode?: string }): Promise<{ episode: string; obs: number[] } | { error: string }> {
        try {
            // Ensure gym server is running
            if (!(await this.ensureGymServer())) {
                return { error: "Failed to start gym server" };
            }

            const episodeId = uuid();
            
            // Send create command to gym server
            const result = await this.sendCommand({
                action: "create",
                episode_id: episodeId,
                env_name: environment,
                render_mode: render_mode
            });

            if (!result.success) {
                return { error: result.error };
            }

            const episode: Episode = {
                episode: episodeId,
                environment,
                current_obs: result.obs,
                total_reward: 0,
                step_count: 0,
                done: false,
                render_mode,
            };

            this.episodes.set(episodeId, episode);
            return { episode: episodeId, obs: result.obs };

        } catch (error) {
            return { error: `Failed to create environment: ${error.message}` };
        }
    }

    async step({ episode, action }: { episode: string; action: number[] }): Promise<{ episode: string; obs: number[]; reward: number; done: boolean; info: any } | { error: string }> {
        const episodeData = this.episodes.get(episode);
        if (!episodeData) {
            return { error: "Episode not found" };
        }

        try {
            // Send step command to gym server
            const result = await this.sendCommand({
                action: "step",
                episode_id: episode,
                action_data: action
            });

            if (!result.success) {
                return { error: result.error };
            }

            // Update episode state
            episodeData.current_obs = result.obs;
            episodeData.total_reward += result.reward;
            episodeData.step_count += 1;
            episodeData.done = result.done;

            return {
                episode,
                obs: result.obs,
                reward: result.reward,
                done: result.done,
                info: result.info
            };

        } catch (error) {
            return { error: `Failed to step environment: ${error.message}` };
        }
    }

    async reset({ episode }: { episode: string }): Promise<{ episode: string; obs: number[] } | { error: string }> {
        const episodeData = this.episodes.get(episode);
        if (!episodeData) {
            return { error: "Episode not found" };
        }

        try {
            // Send reset command to gym server
            const result = await this.sendCommand({
                action: "reset",
                episode_id: episode
            });

            if (!result.success) {
                return { error: result.error };
            }

            // Reset episode state
            episodeData.current_obs = result.obs;
            episodeData.total_reward = 0;
            episodeData.step_count = 0;
            episodeData.done = false;

            return { episode, obs: result.obs };

        } catch (error) {
            return { error: `Failed to reset environment: ${error.message}` };
        }
    }

    async render({ episode }: { episode: string }): Promise<{ episode: string } | { error: string }> {
        const episodeData = this.episodes.get(episode);
        if (!episodeData) {
            return { error: "Episode not found" };
        }

        // Only render if render_mode is "human"
        if (episodeData.render_mode !== "human") {
            return { episode }; // Skip rendering for non-human modes
        }

        try {
            // Send render command to gym server
            const result = await this.sendCommand({
                action: "render",
                episode_id: episode
            });

            if (!result.success) {
                return { error: result.error };
            }

            return { episode };
        } catch (error) {
            return { error: `Failed to render: ${error.message}` };
        }
    }

    // Add cleanup method
    async cleanup(): Promise<void> {
        try {
            if (this.gymProcessStdin) {
                await this.sendCommand({ action: "exit" });
                this.gymProcessStdin.close();
            }
            if (this.gymProcess) {
                await this.gymProcess.status;
            }
        } catch (error) {
            console.warn("Error during cleanup:", error);
        }
    }

    // Query functions
    _getEpisode({ episode }: { episode: string }): Episode[] {
        const episodeData = this.episodes.get(episode);
        return episodeData ? [episodeData] : [];
    }

    _getAllEpisodes({}): Episode[] {
        return Array.from(this.episodes.values());
    }
}
