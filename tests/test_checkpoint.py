"""Copied checkpoints retain their training step and preprocessing assets."""
import json

import pytest

from lingbot_pillow_inference.model import PROJECT, checkpoint_assets, checkpoint_files


@pytest.mark.parametrize('label,step', [('global_step_6000', 6000), ('global_step_7500_wp', 7500)])
@pytest.mark.parametrize('use_parent', [False, True])
def test_copied_checkpoint(tmp_path, label, step, use_parent):
    directory = tmp_path / label / 'hf_ckpt'
    directory.mkdir(parents=True)
    shard = directory / 'model-00001-of-00001.safetensors'
    shard.write_bytes(bytes(128))
    index = {'weight_map': {'weight': shard.name}}
    (directory / 'model.safetensors.index.json').write_text(json.dumps(index))
    assert checkpoint_files(directory.parent if use_parent else directory) == (
        directory, step, index, [shard])
    shard.unlink()
    with pytest.raises(ValueError, match='Missing/invalid inference shard'):
        checkpoint_files(directory)


@pytest.mark.parametrize('label', ['lingbot-vla-v2-6b', 'global_step_latest',
                                  'global_step_7500wp', 'global_step_7500_'])
def test_reject_ambiguous_checkpoint(tmp_path, label):
    with pytest.raises(ValueError, match='Select an explicit'):
        checkpoint_files(tmp_path / label / 'hf_ckpt')


@pytest.mark.parametrize('label,step', [('hf_ckpt_10000', 10000), ('hf_ckpt_2000_one_box', 2000),
                                       ('hf_ckpt_5000_reference_panel', 5000), ('hf_ckpt_2500_native', 2500),
                                       ('hf_ckpt_6000_place_reference_panel', 6000), ('hf_ckpt_800_release_native', 800)])
def test_flat_export_has_its_own_assets(tmp_path, label, step):
    directory = tmp_path / label
    directory.mkdir()
    shard = directory / 'model.safetensors'
    shard.write_bytes(bytes(128))
    index = {'weight_map': {'weight': shard.name}}
    (directory / 'model.safetensors.index.json').write_text(json.dumps(index))
    assert checkpoint_files(directory) == (directory, step, index, [shard])
    (tmp_path / 'inference_assets').mkdir()
    assert checkpoint_assets(directory) == directory / 'inference_assets'
    for invalid in ('hf_ckpt_latest', 'hf_ckpt_10000_copy', 'hf_ckpt_', 'hf_ckpt_one_box'):
        with pytest.raises(ValueError, match='Select an explicit'):
            checkpoint_files(tmp_path / invalid)


def test_training_assets_precedence(tmp_path):
    directory = tmp_path / 'global_step_7500_wp' / 'hf_ckpt'
    directory.mkdir(parents=True)
    assert checkpoint_assets(directory) == PROJECT / 'assets'
    bundled = directory.parent / 'inference_assets'
    bundled.mkdir()
    assert checkpoint_assets(directory) == bundled
    override = tmp_path / 'explicit_assets'
    assert checkpoint_assets(directory, override) == override
