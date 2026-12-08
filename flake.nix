{
  description = "gufo 0.40.0 with the pplx-decider extension";
  inputs.gufo.url = "github:gufo-org/gufo/37f2000f4a46aea9a63e481c1fa26c7b014d4f21";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
