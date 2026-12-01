"""Adapt two official question forms to SymPL's symbolic layout."""

import re

import numpy as np


POLICY = "height_higher_option_entities_and_single_target_front_behind_v1"


def relation_overrides(native, row):
    choices = [" ".join(value.lower().split()) for value in row["options"].values()]
    if len(choices) != 2 or len(set(choices)) != 2:
        return {}
    if row["category"] == "height_higher" and "camera" not in choices and re.search(
        r"\bwhich object has a higher location\?\s*$", row["question"], re.I
    ):
        # Sorting keeps detection order stable across circular permutations.
        entities = sorted(choices)

        def get_objects_of_interest(vlm_model, prompt_parser, image, prompt, conv_history=None):
            return entities.copy(), conv_history

        def get_reference_viewer(vlm_model, prompt_parser, image, prompt, objects_of_interest, conv_history=None):
            return "camera", [*objects_of_interest, "camera"], conv_history

        return {
            "get_objects_of_interest": get_objects_of_interest,
            "get_reference_viewer": get_reference_viewer,
        }
    if row["category"] == "orientation_in_front_of" and set(choices) == {"in front of", "behind"}:
        return front_behind_overrides(native)
    return {}


def front_behind_overrides(native):
    project = native.do_projection_2d
    partition = native.do_bipartition
    read = native.symbolic_layout_prompting
    single_target = False

    def do_projection_2d(abstract_scene, ref_viewer, category):
        nonlocal single_target
        single_target = False
        scene = abstract_scene["camera"]
        targets = [name for name in scene if name not in {ref_viewer, "camera", "top_view"}]
        if category != "front_behind" or len(targets) != 1 or ref_viewer not in scene:
            return project(abstract_scene, ref_viewer, category)
        viewer = scene[ref_viewer]
        forward = np.asarray(viewer["orientation"], dtype=float)
        offset = np.asarray(scene[targets[0]]["position"], dtype=float) - viewer["position"]
        norm = np.linalg.norm(forward)
        if (forward.shape != (3,) or offset.shape != (3,)
                or not np.isfinite(norm) or norm < 1e-8 or not np.isfinite(offset).all()):
            return project(abstract_scene, ref_viewer, category)
        forward = forward / norm
        depth = float(offset @ forward)
        if abs(depth) < 1e-6:
            return project(abstract_scene, ref_viewer, category)
        right = np.cross(forward, [0, -1, 0])
        right_norm = np.linalg.norm(right)
        lateral = float(offset @ right / right_norm) if right_norm > 1e-8 else 0.0
        center = 256
        scale = 200 / max(abs(depth), abs(lateral))
        # Keep the 10px-radius target dot fully inside its side of the boundary.
        vertical = np.copysign(max(20, abs(depth) * scale), depth)
        u = np.array([center + lateral * scale])
        v = np.array([center - vertical])
        single_target = True
        meta = dict(cx=center, cy=center, cy_i=center, projection_frame="viewer_forward_half_plane",
                    signed_forward_distance=depth, lateral_distance=lateral, scale_s=scale)
        return u, v, meta, np.array([[lateral, 0, depth]]), np.zeros(3), targets, True

    def do_bipartition(u, v, colors_np, meta, category, ref_color_name):
        if not single_target:
            return partition(u, v, colors_np, meta, category, ref_color_name)
        return [dict(type="rectangle", coords=[(0, 0), (511, meta["cy_i"] - 1)], color=ref_color_name)], u, v

    def symbolic_layout_prompting(vlm_model, prompt_parser, category, prompt, simple_img,
                                  obj_color_dict, conv_history=None, **sympl_args):
        if not single_target:
            return read(vlm_model, prompt_parser, category, prompt, simple_img, obj_color_dict,
                        conv_history=conv_history, **sympl_args)
        reference_color = obj_color_dict["ref"]
        target_color, = [color for name, color in obj_color_dict.items() if name != "ref"]
        text = (f"In the layout, is the {target_color} dot in the {reference_color} area or the black area? "
                f"Answer with only {reference_color.upper()} or BLACK.")
        response = vlm_model.process_messages([{
            "role": "user", "content": [{"type": "image", "image": simple_img}, {"type": "text", "text": text}],
        }])
        match = re.fullmatch(
            rf"(?:the {re.escape(target_color)} dot is (?:located )?in (?:the )?)?"
            rf"['\"]?({re.escape(reference_color)}|black)['\"]?(?: area)?[.!]?",
            response.strip(), re.I,
        )
        if match is None:
            return "fail"
        if match[1].lower() == reference_color:
            return "in front of"
        return "behind"

    return dict(do_projection_2d=do_projection_2d, do_bipartition=do_bipartition,
                symbolic_layout_prompting=symbolic_layout_prompting)
