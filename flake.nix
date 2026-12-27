{
  description = "gufo 0.45.0 with the pplx-decider extension as a module";
  inputs.gufo.url = "github:gufo-org/gufo/3b440f2445c2901626220821dc0f0ebb7b6a52c1";
  outputs = { self, gufo }: {
    # gufo 0.45.0 plus this extension, built as a module the way
    # `gufo extension install` builds it. gufo.cachix.org saves compiling gufo,
    # but Nix uses it only for a trusted user (README "Install").
    packages.x86_64-linux.default = gufo.lib.x86_64-linux.withExtensionModules {
      extensions = [ self ];
    };
    # `nix develop`: clang-format (C++/HIP, .clang-format) and ruff (Python),
    # from the nixpkgs gufo pins.
    devShells.x86_64-linux.default =
      let pkgs = gufo.inputs.nixpkgs.legacyPackages.x86_64-linux;
      in pkgs.mkShell { packages = [ pkgs.clang-tools pkgs.ruff ]; };
  };
}
