{ pkgs ? import <nixpkgs> {}}:
let
  fhs = pkgs.buildFHSEnv {
    name = "pixi-dev-env";

    targetPkgs = _: [
      pkgs.pixi
      pkgs.libz
      pkgs.vulkan-loader
    ];
  };
in fhs.env
