import torch
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import Dropdown, Checkbox, VBox, HBox, Label, Output
from IPython.display import display
from typing import List, Optional, Tuple, Union, Dict
from .nam import *
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# Weird workaround, for when the nam_pt package is present (also called nam)
if 'NAM' not in globals():
    print("nam not defined, defining dummy..")
    class NAM:
        pass
else:
    print("nam defined")

class DataInfo:
    def __init__(self):
        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []
        self.encoded_groups: Dict[str, dict] = {}
        self.feature_names_ordered: List[str] = []  # All features, in the order they appear in the data
        self.feature_indices: List[int] = []      # Used by pytorch impl of nam

    def compute_feature_indices(self, columns):
        # Numeric groups
        for col in self.numeric_features:
            self.feature_indices.append([columns.get_loc(col)])

        # Categorical groups
        for col in self.categorical_features:
            self.feature_indices.append(self.encoded_groups[col]["column_indices"])
    
    def compute_encoded_groups(self, columns):
        if not self.categorical_features:
            raise ValueError("No categorical features defined.")
        
        for cat_feature in self.categorical_features:
            self.encoded_groups[cat_feature] = {
                "column_names": columns[columns.str.startswith(f"{cat_feature}_")].tolist(),
                "column_indices": [columns.get_loc(col) for col in columns if col.startswith(f"{cat_feature}_")]
            }

    def __repr__(self):
        return f"Numeric features: {self.numeric_features}\nCategorical features: {self.categorical_features}\nEncoded groups: {self.encoded_groups}\nFeature indices: {self.feature_indices}"

class NAMVisualizer:
    """
    Interactive visualizer for Neural Additive Models (NAM).
    
    Similar to EBMVisualizer but adapted for NAM models that learn
    feature contributions through neural networks.
    """
    
    def __init__(self, models: Union[NAM, List[NAM]], data_info: DataInfo, model_names: Optional[List[str]] = None, training_data: Optional[np.ndarray] = None):
        
        self.models = models if isinstance(models, (list, tuple)) else [models]
        self.data_info = data_info
        self.model_names = model_names or [f"Model {i+1}" for i in range(len(self.models))]
        self.feature_options = self._get_feature_options()
        self.output = Output()
        self.current_fig = None 
        
        self.training_data = training_data  # Optional data for range estimation

        self.model_checkboxes = [Checkbox(value=True, description=name) for name in self.model_names]
        self.feature_dropdown = Dropdown(options=self.feature_options, description='Feature:')
        
        for cb in self.model_checkboxes:
            cb.observe(self._update_plot, names='value')    
        self.feature_dropdown.observe(self._update_plot, names='value')
    
    def show(self):
        """Display the interactive visualization widget."""
        display(
            HBox([
                VBox([
                    self.feature_dropdown, 
                    Label("Visible Models:"), 
                    VBox(self.model_checkboxes)
                ]),
                self.output
            ])
        )
        self._update_plot()
        
    def _get_feature_range_from_data(self, feature_idx: int) -> Tuple[float, float]:
        """Extract feature range from reference data."""
        if self.training_data is None:
            return -3.0, 3.0

        feature_indices = self.data_info.feature_indices[feature_idx]

        if len(feature_indices) == 1:  # Numeric feature
            col_idx = feature_indices[0]
            feature_values = self.training_data[:, col_idx]
            min_val = float(torch.min(feature_values))
            max_val = float(torch.max(feature_values))
            
            # Add padding
            padding = (max_val - min_val) * 0.1
            return min_val - padding, max_val + padding
        
        return -3.0, 3.0
    
    def _get_feature_options(self):
        """Get feature options using DataInfo object."""
        options = []
        
        # Add numeric features
        for idx, feature_name in enumerate(self.data_info.numeric_features):
            display_name = f"{feature_name} (numeric)"
            options.append((display_name, idx))
        
        # Add categorical features
        start_idx = len(self.data_info.numeric_features)
        for idx, feature_name in enumerate(self.data_info.categorical_features):
            display_name = f"{feature_name} (categorical)"
            feature_idx = start_idx + idx
            options.append((display_name, feature_idx))
        
        return options

    def _is_categorical_feature(self, feature_idx: int) -> bool:
        """Check if a feature is categorical (multi-dimensional/one-hot encoded)."""
        feature_indices = self.data_info.feature_indices[feature_idx]
        return len(feature_indices) > 1
    
    def _get_category_names(self, cat_feature_idx: int) -> List[str]:
        """Get category names for a categorical feature."""
        # Find the categorical feature name by its index
        if cat_feature_idx < len(self.data_info.numeric_features):
            raise ValueError("Make sure categorical feature column come after numeric features.")
        
        # Adjust index to get the categorical feature
        cat_idx = cat_feature_idx - len(self.data_info.numeric_features)
        
        if cat_idx < len(self.data_info.categorical_features):
            feature_name = self.data_info.categorical_features[cat_idx]
            
            if feature_name in self.data_info.encoded_groups:
                ohe_cols = self.data_info.encoded_groups[feature_name]["column_names"]
                category_names = []
                for col_name in ohe_cols:
                    category = col_name.replace(f"{feature_name}_", "")
                    category_names.append(category)
                return category_names
        
        # Fallback: create generic category names
        feature_indices = self.data_info.feature_indices[cat_feature_idx]
        return [f"Category_{i}" for i in range(len(feature_indices))]
    
    def _get_feature_contribution_numeric(self, model: NAM, feature_idx: int, x_range: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Get feature contribution for a numeric feature across a range of values."""
        if x_range is None:
            x_min, x_max = self._get_dynamic_range(model, feature_idx)
            x_range = np.linspace(x_min, x_max, 100)
        
        model.eval()
        model = model.cpu()
        contributions = []
        
        with torch.no_grad():
            for x_val in x_range:
                feature_input = torch.tensor([[x_val]], dtype=torch.float32, device=torch.device("cpu"))
                contrib = model.feature_nets[feature_idx](feature_input)
                contributions.append(contrib.item())
        
        return x_range, np.array(contributions)
    
    def _get_feature_contribution_categorical(self, model: NAM, feature_idx: int) -> np.ndarray:
        """
        Get feature contribution for each category in a categorical feature.
        """
        model.eval()
        model = model.cpu()
        feature_indices = self.data_info.feature_indices[feature_idx]
        contributions = []
        
        with torch.no_grad():
            for i in range(len(feature_indices)):
                feature_input = torch.zeros(1, len(feature_indices), dtype=torch.float32, device=torch.device("cpu"))
                feature_input[0, i] = 1.0  # Set the i-th position to 1 (one-hot)
                
                contrib = model.feature_nets[feature_idx](feature_input)
                contributions.append(contrib.item())
        
        return np.array(contributions)

    def _update_plot(self, change=None):
        """Update the plot when dropdown or checkbox values change."""
        with self.output:
            # Clear previous state
            self.output.clear_output(wait=True)

            self.current_fig = plt.figure(figsize=(10, 8), constrained_layout=True, clear=True)
            
            selected_idx = self.feature_dropdown.value
            selected_name = next(name for name, idx in self.feature_options if idx == selected_idx)
            colors = plt.get_cmap("tab10").colors

            is_categorical = self._is_categorical_feature(selected_idx)

            # main plot on top, histogram below
            gs = plt.GridSpec(2, 1, height_ratios=[4, 1], hspace=0.1, figure=self.current_fig)
            ax_main = plt.subplot(gs[0])
            ax_hist = plt.subplot(gs[1], sharex=ax_main)

            if is_categorical:
                category_names = self._get_category_names(selected_idx)
                
                # bar positions
                n_categories = len(category_names)
                bar_width = 0.8 / len([cb for cb in self.model_checkboxes if cb.value])
                bar_positions = np.arange(n_categories)
                
                # contributions
                for i, (model, name, checkbox) in enumerate(zip(self.models, self.model_names, self.model_checkboxes)):
                    if checkbox.value:
                        try:
                            contributions = self._get_feature_contribution_categorical(model, selected_idx)
                            # Offset bars for multiple models
                            offset = (i - len([cb for cb in self.model_checkboxes if cb.value])/2 + 0.5) * bar_width
                            ax_main.bar(bar_positions + offset, contributions, 
                                    width=bar_width, label=name, 
                                    color=colors[i % len(colors)], alpha=0.8)
                        except Exception as e:
                            print(f"Error plotting {name}: {e}")
                
                
                if self.training_data is not None:
                    self._add_histogram(ax_hist, selected_idx, is_categorical=True, bar_positions=bar_positions)
                
                ax_main.set_xticks(bar_positions)
                ax_main.set_ylabel("Contribution")
                ax_main.grid(True, alpha=0.3)
                ax_hist.set_xticks(bar_positions)
                ax_hist.set_xticklabels(category_names, rotation=45, ha='right')
                
            else:
                x_min, x_max = self._get_feature_range_from_data(selected_idx)
                x_range = np.linspace(x_min, x_max, 100)
                
                for i, (model, name, checkbox) in enumerate(zip(self.models, self.model_names, self.model_checkboxes)):
                    if checkbox.value:
                        try:
                            x_vals, contributions = self._get_feature_contribution_numeric(model, selected_idx, x_range)
                            ax_main.plot(x_vals, contributions, label=name, marker='o',
                                       markersize=2, color=colors[i % len(colors)])
                        except Exception as e:
                            print(f"Error plotting {name}: {e}")
                
                if self.training_data is not None:
                    self._add_histogram(ax_hist, selected_idx, is_categorical=False, 
                                        x_min=x_min, x_max=x_max)
                
                ax_main.set_ylabel("Contribution")
                ax_main.grid(True, alpha=0.3)
        
                ax_main.legend()
                ax_hist.set_xlabel("Feature Value")
                ax_hist.set_ylabel("Density")
                ax_hist.grid(True, alpha=0.3)
            
            self.current_fig.suptitle(f"Feature Contributions - {selected_name}", fontsize=14)
            plt.show(self.current_fig)

    def _add_histogram(self, ax, feature_idx: int, is_categorical: bool=False, 
                       x_min: float=None, x_max: float=None, bar_positions: np.ndarray=None):
        """Unified method to add histogram showing distribution of feature values."""
        feature_indices = self.data_info.feature_indices[feature_idx]

        if is_categorical:
            category_counts = []
            for col_idx in feature_indices:
                count = self.training_data[:, col_idx].sum().item()
                category_counts.append(count)
            
            total_samples = len(self.training_data)
            proportions = np.array(category_counts) / total_samples
            
            ax.bar(bar_positions, proportions, alpha=0.7, color='lightblue', 
                   width=0.8, edgecolor='black', linewidth=0.5)
            
            for i, prop in enumerate(proportions):
                ax.text(bar_positions[i], prop + max(proportions) * 0.02, 
                       f'{prop:.2f}', ha='center', va='bottom', color='blue', fontsize=8)
                       
            ax.set_ylim(0, max(proportions) * 1.1)
        else:
            col_idx = feature_indices[0]
            feature_values = self.training_data[:, col_idx].cpu().numpy()
            
            ax.hist(feature_values, bins=50, alpha=0.7, color='lightblue', 
                    density=True, edgecolor='black', linewidth=0.5)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(0, ax.get_ylim()[1])

class NAMVariationalVisualizer(NAMVisualizer):
    """
    Interactive visualizer for Neural Additive Models (NAM) with variational/bootstrap models.
    
    Takes a list of lists of models, where each inner list represents variations (bootstraps)
    of the same model. Plots individual variations with low alpha and their average with high alpha.
    """
    
    def __init__(self, model_lists: List[List[NAM]], data_info: DataInfo, 
                 model_names: Optional[List[str]] = None, training_data: Optional[np.ndarray] = None):
        
        self.model_lists = model_lists
        self.data_info = data_info
        self.model_names = model_names or [f"Model {i+1}" for i in range(len(model_lists))]
        self.feature_options = self._get_feature_options()
        self.output = Output()
        self.current_fig = None 
        
        self.training_data = training_data

        # Create checkboxes for each model list (not individual models)
        self.model_checkboxes = [Checkbox(value=True, description=name) for name in self.model_names]
        self.feature_dropdown = Dropdown(options=self.feature_options, description='Feature:')
        
        for cb in self.model_checkboxes:
            cb.observe(self._update_plot, names='value')    
        self.feature_dropdown.observe(self._update_plot, names='value')
    
    def _get_model_list_contribution_numeric(self, model_list: List[NAM], feature_idx: int, 
                                           x_range: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        """
        Get feature contributions for all models in a list and compute their average.
        
        Returns:
            x_range: The x values
            individual_contributions: List of contribution arrays, one per model
            average_contributions: Average contribution across all models
        """
        if x_range is None:
            x_min, x_max = self._get_feature_range_from_data(feature_idx)
            x_range = np.linspace(x_min, x_max, 100)
        
        individual_contributions = []
        
        for model in model_list:
            model.eval()
            model = model.cpu()
            contributions = []
            
            with torch.no_grad():
                for x_val in x_range:
                    feature_input = torch.tensor([[x_val]], dtype=torch.float32, device=torch.device("cpu"))
                    contrib = model.feature_nets[feature_idx](feature_input)
                    contributions.append(contrib.item())
            
            individual_contributions.append(np.array(contributions))
        
        # Compute average
        average_contributions = np.mean(individual_contributions, axis=0)
        
        return x_range, individual_contributions, average_contributions
    
    def _get_model_list_contribution_categorical(self, model_list: List[NAM], feature_idx: int) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Get feature contributions for categorical features for all models in a list and compute their average.
        
        Returns:
            individual_contributions: List of contribution arrays, one per model
            average_contributions: Average contribution across all models
        """
        feature_indices = self.data_info.feature_indices[feature_idx]
        individual_contributions = []
        
        for model in model_list:
            model.eval()
            model = model.cpu()
            contributions = []
            
            with torch.no_grad():
                for i in range(len(feature_indices)):
                    feature_input = torch.zeros(1, len(feature_indices), dtype=torch.float32, device=torch.device("cpu"))
                    feature_input[0, i] = 1.0  # Set the i-th position to 1 (one-hot)
                    
                    contrib = model.feature_nets[feature_idx](feature_input)
                    contributions.append(contrib.item())
            
            individual_contributions.append(np.array(contributions))
        
        # Compute average
        average_contributions = np.mean(individual_contributions, axis=0)
        
        return individual_contributions, average_contributions

    def _update_plot(self, change=None):
        """Update the plot when dropdown or checkbox values change."""
        with self.output:
            # Clear previous state
            self.output.clear_output(wait=True)

            self.current_fig = plt.figure(figsize=(10, 8), constrained_layout=True, clear=True)
            
            selected_idx = self.feature_dropdown.value
            selected_name = next(name for name, idx in self.feature_options if idx == selected_idx)
            colors = plt.get_cmap("tab10").colors

            is_categorical = self._is_categorical_feature(selected_idx)

            # main plot on top, histogram below
            gs = plt.GridSpec(2, 1, height_ratios=[4, 1], hspace=0.1, figure=self.current_fig)
            ax_main = plt.subplot(gs[0])
            ax_hist = plt.subplot(gs[1], sharex=ax_main)

            if is_categorical:
                category_names = self._get_category_names(selected_idx)
                
                # bar positions
                n_categories = len(category_names)
                selected_model_lists = [(model_list, name) for model_list, name, checkbox in 
                                      zip(self.model_lists, self.model_names, self.model_checkboxes) 
                                      if checkbox.value]
                
                bar_width = 0.8 / len(selected_model_lists) if selected_model_lists else 0.8
                bar_positions = np.arange(n_categories)
                
                # contributions for each model list
                for i, (model_list, name) in enumerate(selected_model_lists):
                    try:
                        individual_contribs, avg_contribs = self._get_model_list_contribution_categorical(model_list, selected_idx)
                        
                        # Offset bars for multiple model lists
                        offset = (i - len(selected_model_lists)/2 + 0.5) * bar_width
                        current_positions = bar_positions + offset
                        color = colors[i % len(colors)]
                        
                        # Plot individual model contributions with low alpha
                        for j, contrib in enumerate(individual_contribs):
                            alpha = 0.5
                            label_individual = f"{name} (individual)" if j == 0 else None
                            ax_main.bar(current_positions, contrib, 
                                      width=bar_width, alpha=alpha, 
                                      color=color, label=label_individual)
                        
                        # Plot average with high alpha
                        ax_main.bar(current_positions, avg_contribs, 
                                  width=bar_width, alpha=0.8, 
                                  color=color, label=f"{name} (average)",
                                  edgecolor='black', linewidth=0.5)
                        
                    except Exception as e:
                        print(f"Error plotting {name}: {e}")
                
                if self.training_data is not None:
                    self._add_histogram(ax_hist, selected_idx, is_categorical=True, bar_positions=bar_positions)
                
                ax_main.set_xticks(bar_positions)
                ax_main.set_ylabel("Contribution")
                ax_main.grid(True, alpha=0.3)
                ax_hist.set_xticks(bar_positions)
                ax_hist.set_xticklabels(category_names, rotation=45, ha='right')
                
            else:
                x_min, x_max = self._get_feature_range_from_data(selected_idx)
                x_range = np.linspace(x_min, x_max, 100)
                
                selected_model_lists = [(model_list, name) for model_list, name, checkbox in 
                                      zip(self.model_lists, self.model_names, self.model_checkboxes) 
                                      if checkbox.value]
                
                for i, (model_list, name) in enumerate(selected_model_lists):
                    try:
                        x_vals, individual_contribs, avg_contribs = self._get_model_list_contribution_numeric(model_list, selected_idx, x_range)
                        color = colors[i % len(colors)]
                        
                        # Plot individual model contributions with low alpha
                        for j, contrib in enumerate(individual_contribs):
                            alpha = 0.5
                            label_individual = f"{name} (individual)" if j == 0 else None
                            ax_main.plot(x_vals, contrib, color=color, alpha=alpha, 
                                       linewidth=1, label=label_individual)
                        
                        # Plot average with high alpha
                        ax_main.plot(x_vals, avg_contribs, color=color, alpha=0.8, 
                                   linewidth=2, marker='o', markersize=2,
                                   label=f"{name} (average)")
                        
                    except Exception as e:
                        print(f"Error plotting {name}: {e}")
                
                if self.training_data is not None:
                    self._add_histogram(ax_hist, selected_idx, is_categorical=False, 
                                        x_min=x_min, x_max=x_max)
                
                ax_main.set_ylabel("Contribution")
                ax_main.grid(True, alpha=0.3)
                ax_hist.set_xlabel("Feature Value")
                ax_hist.set_ylabel("Density")
                ax_hist.grid(True, alpha=0.3)
            
            ax_main.legend()
            self.current_fig.suptitle(f"Feature Contributions (Variational) - {selected_name}", fontsize=14)
            plt.show(self.current_fig)
