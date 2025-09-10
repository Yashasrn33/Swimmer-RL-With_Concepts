// Implementation of Logging concept for training progress tracking
import { ensureDir } from "https://deno.land/std@0.208.0/fs/ensure_dir.ts";

function uuid(): string {
    return crypto.randomUUID();
}

interface Logger {
    logger: string;
    output_dir: string;
    session: string;
    log_level: string;
}

interface Metric {
    metric: string;
    logger: string;
    episode: number;
    reward: number;
    loss: number;
    timestamp: number;
}

export class LoggingConcept {
    private loggers: Map<string, Logger> = new Map();
    private metrics: Map<string, Metric> = new Map();
    private loggerMetrics: Map<string, string[]> = new Map(); // logger_id -> metric_ids

    async create_logger({ 
        logger, 
        output_dir, 
        session 
    }: { 
        logger: string; 
        output_dir: string; 
        session: string; 
    }): Promise<{ logger: string } | { error: string }> {
        try {
            if (this.loggers.has(logger)) {
                return { error: "Logger already exists" };
            }

            // Ensure output directory exists
            await ensureDir(output_dir);

            const loggerData: Logger = {
                logger,
                output_dir,
                session,
                log_level: "INFO",
            };

            this.loggers.set(logger, loggerData);
            this.loggerMetrics.set(logger, []);

            return { logger };
        } catch (error) {
            return { error: `Failed to create logger: ${error.message}` };
        }
    }

    async log_episode({ 
        logger, 
        episode, 
        reward, 
        loss 
    }: { 
        logger: string; 
        episode: number; 
        reward: number; 
        loss: number; 
    }): Promise<{ logger: string; metric: string } | { error: string }> {
        try {
            const loggerData = this.loggers.get(logger);
            if (!loggerData) {
                return { error: "Logger not found" };
            }

            const metricId = uuid();
            const metric: Metric = {
                metric: metricId,
                logger,
                episode,
                reward,
                loss,
                timestamp: Date.now(),
            };

            this.metrics.set(metricId, metric);
            
            const loggerMets = this.loggerMetrics.get(logger) || [];
            loggerMets.push(metricId);
            this.loggerMetrics.set(logger, loggerMets);

            // Write to CSV file
            const csvPath = `${loggerData.output_dir}/metrics.csv`;
            const csvLine = `${episode},${reward},${loss},${metric.timestamp}\n`;
            
            try {
                // Check if file exists to add header
                const fileInfo = await Deno.stat(csvPath);
                await Deno.writeTextFile(csvPath, csvLine, { append: true });
            } catch {
                // File doesn't exist, create with header
                const header = "episode,reward,loss,timestamp\n";
                await Deno.writeTextFile(csvPath, header + csvLine);
            }

            return { logger, metric: metricId };
        } catch (error) {
            return { error: `Failed to log episode: ${error.message}` };
        }
    }

    async save_plot({ 
        logger, 
        plot_type 
    }: { 
        logger: string; 
        plot_type: string; 
    }): Promise<{ logger: string; file_path: string } | { error: string }> {
        try {
            const loggerData = this.loggers.get(logger);
            if (!loggerData) {
                return { error: "Logger not found" };
            }

            const metricIds = this.loggerMetrics.get(logger) || [];
            if (metricIds.length === 0) {
                return { error: "No metrics to plot" };
            }

            // Get all metrics for this logger
            const allMetrics = metricIds
                .map(id => this.metrics.get(id))
                .filter((metric): metric is Metric => metric !== undefined)
                .sort((a, b) => a.episode - b.episode);

            // Create Python script to generate plot
            const episodes = allMetrics.map(m => m.episode);
            const rewards = allMetrics.map(m => m.reward);
            const losses = allMetrics.map(m => m.loss);

            const plotScript = `
import matplotlib.pyplot as plt
import json
import sys

try:
    episodes = ${JSON.stringify(episodes)}
    
    if "${plot_type}" == "reward":
        rewards = ${JSON.stringify(rewards)}
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, rewards, 'b-', linewidth=2)
        plt.title('Episode Rewards Over Time')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.grid(True, alpha=0.3)
        plt.savefig('${loggerData.output_dir}/reward_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    elif "${plot_type}" == "loss":
        losses = ${JSON.stringify(losses)}
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, losses, 'r-', linewidth=2)
        plt.title('Training Loss Over Time')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.savefig('${loggerData.output_dir}/loss_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    else:
        # Combined plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
        
        rewards = ${JSON.stringify(rewards)}
        losses = ${JSON.stringify(losses)}
        
        ax1.plot(episodes, rewards, 'b-', linewidth=2)
        ax1.set_title('Episode Rewards Over Time')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(episodes, losses, 'r-', linewidth=2)
        ax2.set_title('Training Loss Over Time')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Loss')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('${loggerData.output_dir}/combined_plot.png', dpi=300, bbox_inches='tight')
        plt.close()

    result = {"success": True}
    print(json.dumps(result))
    
except Exception as e:
    result = {"success": False, "error": str(e)}
    print(json.dumps(result))
`;

            const scriptPath = `/tmp/plot_${uuid()}.py`;
            await Deno.writeTextFile(scriptPath, plotScript);

            const process = new Deno.Command("python3", {
                args: [scriptPath],
                stdout: "piped",
                stderr: "piped",
            });

            const { code, stdout, stderr } = await process.output();
            await Deno.remove(scriptPath);

            if (code !== 0) {
                const errorText = new TextDecoder().decode(stderr);
                return { error: `Plot generation failed: ${errorText}` };
            }

            const output = new TextDecoder().decode(stdout);
            const result = JSON.parse(output);

            if (!result.success) {
                return { error: result.error };
            }

            const filename = plot_type === "reward" ? "reward_plot.png" : 
                            plot_type === "loss" ? "loss_plot.png" : "combined_plot.png";
            const file_path = `${loggerData.output_dir}/${filename}`;

            return { logger, file_path };
        } catch (error) {
            return { error: `Failed to save plot: ${error.message}` };
        }
    }

    async export_csv({ logger }: { logger: string }): Promise<{ logger: string; file_path: string } | { error: string }> {
        try {
            const loggerData = this.loggers.get(logger);
            if (!loggerData) {
                return { error: "Logger not found" };
            }

            const file_path = `${loggerData.output_dir}/metrics.csv`;
            
            // CSV is already being written in log_episode, so just return the path
            return { logger, file_path };
        } catch (error) {
            return { error: `Failed to export CSV: ${error.message}` };
        }
    }

    // Query functions
    _getLogger({ logger }: { logger: string }): Logger[] {
        const loggerData = this.loggers.get(logger);
        return loggerData ? [loggerData] : [];
    }

    _getMetrics({ logger }: { logger: string }): Metric[] {
        const metricIds = this.loggerMetrics.get(logger) || [];
        return metricIds
            .map(id => this.metrics.get(id))
            .filter((metric): metric is Metric => metric !== undefined)
            .sort((a, b) => a.episode - b.episode);
    }

    _getRecentMetrics({ logger, count }: { logger: string; count: number }): Metric[] {
        const metricIds = this.loggerMetrics.get(logger) || [];
        const recentIds = metricIds.slice(-count);
        return recentIds
            .map(id => this.metrics.get(id))
            .filter((metric): metric is Metric => metric !== undefined)
            .sort((a, b) => a.episode - b.episode);
    }
}
