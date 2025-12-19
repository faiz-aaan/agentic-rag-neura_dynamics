from graph import create_agent_workflow
from IPython.display import Image, display

# 1. Initialize the app with a dummy collection name
# (We just need the structure, not real data)
app = create_agent_workflow(collection_name="visualize_dummy")

try:
    print("Generating graph image...")
    
    # 2. Generate the Mermaid PNG
    image_data = app.get_graph().draw_mermaid_png()

    # 3. Save it to a file
    output_file = "workflow_graph.png"
    with open(output_file, "wb") as f:
        f.write(image_data)

    print(f"✅ Success! Graph saved as '{output_file}'")

except Exception as e:
    print(f"❌ Error generating graph: {e}")
    print("Tip: Ensure you have internet access (this function calls the Mermaid API) or install 'graphviz'.")