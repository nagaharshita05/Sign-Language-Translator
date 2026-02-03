import h5py
import json

model_path = r'D:\Project\models\sign_lstm.h5'

with h5py.File(model_path, 'r+') as f:
    if 'model_config' in f.attrs:
        config_str = f.attrs['model_config']  # already a string
        config = json.loads(config_str)

        # Remove unrecognized keys from InputLayer configs
        for layer in config['config']['layers']:
            if layer['class_name'] == 'InputLayer':
                layer['config'].pop('batch_shape', None)
                layer['config'].pop('optional', None)

        # Save back the modified config
        f.attrs['model_config'] = json.dumps(config)

print("sign_lstm.h5 updated for your current environment!")
