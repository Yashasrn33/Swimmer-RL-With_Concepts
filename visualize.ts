// Script to generate visualization from training data
import { LoggingConcept } from "./concepts/Logging.ts";

async function main() {
    const logging = new LoggingConcept();
    
    // Create a mock logger to test visualization
    const loggerResult = await logging.create_logger({
        logger: "viz_logger",
        output_dir: "./results",
        session: "visualization_demo"
    });
    
    if ("error" in loggerResult) {
        console.error("Failed to create logger:", loggerResult.error);
        return;
    }
    
    console.log("📊 Generating training visualization...");
    
    // Try to generate plot
    const plotResult = await logging.save_plot({
        logger: "viz_logger",
        plot_type: "combined"
    });
    
    if ("error" in plotResult) {
        console.warn("Plot generation failed (expected - no data yet):", plotResult.error);
        console.log("💡 Run some training first to generate plots!");
    } else {
        console.log("✅ Plot saved to:", plotResult.file_path);
    }
}

if (import.meta.main) {
    await main();
}
