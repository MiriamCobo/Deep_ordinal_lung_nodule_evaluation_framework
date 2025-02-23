from binn import BINN, BINNDataLoader, BINNTrainer, BINNExplainer
import pandas as pd

# Load your data
data_matrix = pd.read_csv("/gpfs/projects/computacion/cobom/data/LungAmbition/Proteinas/Data_for_BINN_Diego/sample_datamatrix_0year_upregulated.csv")
design_matrix = pd.read_csv("/gpfs/projects/computacion/cobom/data/LungAmbition/Proteinas/Data_for_BINN_Diego/sample_design_matrix_0year.tsv", sep="\t")

# Initialize BINN
binn = BINN(data_matrix=data_matrix, network_source="reactome", n_layers=20, dropout=0.5)
print(binn)

## Initialize DataLoader
binn_dataloader = BINNDataLoader(binn)

# Create DataLoaders
dataloaders = binn_dataloader.create_dataloaders(
    data_matrix=data_matrix,
    design_matrix=design_matrix,
    feature_column="Protein",
    group_column="group",
    sample_column="sample",
    batch_size=64,
    validation_split=0.3,
)
# Train the model
trainer = BINNTrainer(binn)
trainer.fit(dataloaders=dataloaders, num_epochs=500)

validation_metrics = trainer.evaluate(dataloaders['val'])
print("Validation Metrics:", validation_metrics)

# Explain the model
explainer = BINNExplainer(binn)
explanations = explainer.explain_single(dataloaders)


from binn.plot.network import visualize_binn

layer_specific_top_n = {"0": 15, "1": 7, "2": 7, "3": 7, "4": 5} #Default 10, 7, 5, 5
plt = visualize_binn(
    explanations,
    top_n=layer_specific_top_n,
    plot_size=(40, 30),
    sink_node_size=500,
    node_size_scaling=200,
    edge_width=1,
    node_cmap="coolwarm",
    pathways_mapping="reactome",
    input_entity_mapping="uniprot"
)
plt.title("Interpreted network")
plt.savefig("/gpfs/projects/computacion/cobom/data/LungAmbition/Proteinas/Data_for_BINN_Diego/Reproduce_BINN_Diego")


# ###

# average_explanations = explainer.explain(
#     dataloaders, nr_iterations=3, num_epochs=50, trainer=trainer
# )


# ###

# normalized_average_explanations = explainer.normalize_importances(
#     average_explanations, method="fan"
# )
# normalized_average_explanations
