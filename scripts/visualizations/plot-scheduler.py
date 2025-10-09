# import plotly.graph_objects as go
# from directmultistep.training.utils import smooth_warmup_and_cosine_decay, warmup_and_cosine_decay
# import numpy as np
# from pathlib import Path

# base_dir = Path(__name__).resolve().parent
# save_dir = base_dir / 'data' / 'analysis' / 'dev'
# n_steps = 10_000
# warmup = 1_000
# decay = 5_000
# steps = np.arange(0, n_steps)

# fig = go.Figure()

# # Create decay schedulers once and apply to all steps
# reg_scheduler = warmup_and_cosine_decay(warmup, decay, 0.1)
# smooth_scheduler = smooth_warmup_and_cosine_decay(warmup, decay, 0.1)

# # Apply schedulers to all steps at once using vectorization
# reg_decay = np.array([reg_scheduler(step) for step in steps])
# smooth_decay = np.array([smooth_scheduler(step) for step in steps])

# # Add traces to figure
# fig.add_trace(go.Scatter(x=steps, y=reg_decay, name='Regular Decay'))
# fig.add_trace(go.Scatter(x=steps, y=smooth_decay, name='Smooth Decay'))
# fig.show()


# fig.write_image(str(save_dir / 'scheduler_plot.jpg'), scale=3)
# fig.write_html(str(save_dir / 'scheduler_plot.html'), include_plotlyjs='cdn')
