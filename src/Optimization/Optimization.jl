module Optimization
export available_optimizers, make_optimizer
available_optimizers() = [:projected_gd]
make_optimizer(name::Symbol) = name
end
