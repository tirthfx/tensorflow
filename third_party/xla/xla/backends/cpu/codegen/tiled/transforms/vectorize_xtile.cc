/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"

namespace xla::cpu {

namespace ma = ::mlir::arith;
namespace mm = ::mlir::math;
namespace shlo = ::mlir::stablehlo;
namespace ms = ::mlir::scf;

#define GEN_PASS_DEF_VECTORIZEXTILEPASS
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h.inc"

namespace {

xla::SymbolicMap GetBoundsCheckSymbolicMap(mlir::MLIRContext* ctx, int rank,
                                           llvm::ArrayRef<int64_t> tile_shape) {
  llvm::SmallVector<SymbolicExpr> results;
  results.reserve(4 * rank);
  for (int i = 0; i < rank; ++i) {
    SymbolicExpr offset_expr = xla::CreateDimExpr(i, ctx);
    SymbolicExpr dim_size_expr = xla::CreateDimExpr(rank + i, ctx);
    int64_t size_i = tile_shape[i];

    results.push_back(offset_expr.min(0));
    results.push_back(xla::CreateSymbolicConstant(0, ctx));
    results.push_back(dim_size_expr.min(offset_expr + size_i));
    results.push_back(offset_expr + size_i);
  }
  return xla::SymbolicMap::Get(ctx, 2 * rank, 0, results);
}

mlir::Value GetIsInBoundsCondition(mlir::OpBuilder& builder, mlir::Location loc,
                                   mlir::ValueRange offsets,
                                   mlir::MemRefType memref_type,
                                   llvm::ArrayRef<int64_t> tile_shape,
                                   mlir::Value source_memref) {
  int rank = memref_type.getRank();
  llvm::SmallVector<mlir::Value> operands;
  operands.reserve(2 * rank);
  operands.append(offsets.begin(), offsets.end());
  for (int i = 0; i < rank; ++i) {
    operands.push_back(
        ma::ConstantIndexOp::create(builder, loc, memref_type.getDimSize(i)));
  }

  xla::SymbolicMap symbolic_map =
      GetBoundsCheckSymbolicMap(builder.getContext(), rank, tile_shape);

  std::vector<xla::IndexingMap::Variable> vars(
      2 * rank,
      xla::IndexingMap::Variable{std::numeric_limits<int64_t>::min(),
                                 std::numeric_limits<int64_t>::max()});

  xla::IndexingMap indexing_map(symbolic_map,
                                /*dimensions=*/std::move(vars),
                                /*range_vars=*/{}, /*rt_vars=*/{});

  auto apply_indexing =
      xla::ApplyIndexingOp::create(builder, loc, operands, indexing_map);

  mlir::Value is_in_bounds = nullptr;
  for (int i = 0; i < rank; ++i) {
    mlir::Value min_offset = apply_indexing.getResult(4 * i);
    mlir::Value expected_min_offset = apply_indexing.getResult(4 * i + 1);
    mlir::Value cmp_low = ma::CmpIOp::create(
        builder, loc, ma::CmpIPredicate::eq, min_offset, expected_min_offset);

    mlir::Value min_size = apply_indexing.getResult(4 * i + 2);
    mlir::Value expected_min_size = apply_indexing.getResult(4 * i + 3);
    mlir::Value cmp_high = ma::CmpIOp::create(
        builder, loc, ma::CmpIPredicate::eq, min_size, expected_min_size);

    mlir::Value cmp_dim = ma::AndIOp::create(builder, loc, cmp_low, cmp_high);
    if (is_in_bounds) {
      is_in_bounds = ma::AndIOp::create(builder, loc, is_in_bounds, cmp_dim);
    } else {
      is_in_bounds = cmp_dim;
    }
  }
  return is_in_bounds;
}

mlir::Value GetMask(mlir::OpBuilder& builder, mlir::Location loc,
                    mlir::ValueRange offsets, mlir::MemRefType memref_type,
                    llvm::ArrayRef<int64_t> tile_shape,
                    mlir::Value source_memref, mlir::VectorType vector_type) {
  int64_t rank = memref_type.getRank();
  llvm::SmallVector<mlir::Value> mask_dims;
  mask_dims.reserve(rank);

  mlir::Value zero = ma::ConstantIndexOp::create(builder, loc, 0);

  for (int64_t i = 0; i < rank; ++i) {
    mlir::Value offset = offsets[i];
    mlir::Value tile_size =
        ma::ConstantIndexOp::create(builder, loc, tile_shape[i]);
    mlir::Value dim_size =
        ma::ConstantIndexOp::create(builder, loc, memref_type.getDimSize(i));

    mlir::Value rem = ma::SubIOp::create(builder, loc, dim_size, offset);
    mlir::Value min_val = ma::MinSIOp::create(builder, loc, tile_size, rem);
    mlir::Value max_val = ma::MaxSIOp::create(builder, loc, zero, min_val);
    mask_dims.push_back(max_val);
  }

  auto mask_type =
      mlir::VectorType::get(vector_type.getShape(), builder.getI1Type());
  return mlir::vector::CreateMaskOp::create(builder, loc, mask_type, mask_dims);
}

mlir::ArrayAttr GetInBoundsAttr(mlir::OpBuilder& builder, int64_t rank,
                                bool in_bounds) {
  return builder.getBoolArrayAttr(llvm::SmallVector<bool>(rank, in_bounds));
}

struct ConvertExtractTile
    : public mlir::OpConversionPattern<xtile::ExtractTileOp> {
  using mlir::OpConversionPattern<xtile::ExtractTileOp>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::ExtractTileOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::VectorType result_vector_type = mlir::cast<mlir::VectorType>(
        this->getTypeConverter()->convertType(op.getType()));

    mlir::ValueRange offsets = adaptor.getOffsets();
    mlir::Value source_memref = adaptor.getSource();

    // Check if in bounds
    mlir::Value is_in_bounds = GetIsInBoundsCondition(
        rewriter, op.getLoc(), offsets,
        mlir::cast<mlir::MemRefType>(source_memref.getType()),
        result_vector_type.getShape(), source_memref);

    mlir::Value pad = ma::ConstantOp::create(
        rewriter, op.getLoc(), result_vector_type.getElementType(),
        rewriter.getZeroAttr(result_vector_type.getElementType()));

    // Generate scf.if
    ms::IfOp if_op = ms::IfOp::create(rewriter, op.getLoc(), result_vector_type,
                                      is_in_bounds, /*withElseRegion=*/true);

    // In-bounds branch (Then)
    rewriter.setInsertionPointToStart(if_op.thenBlock());

    mlir::AffineMap permutation_map = mlir::vector::getTransferMinorIdentityMap(
        mlir::cast<mlir::ShapedType>(source_memref.getType()),
        result_vector_type);
    mlir::AffineMapAttr permutation_map_attr =
        mlir::AffineMapAttr::get(permutation_map);
    mlir::ArrayAttr in_bounds_attr =
        GetInBoundsAttr(rewriter, result_vector_type.getRank(), true);

    mlir::Value in_bounds_read = mlir::vector::TransferReadOp::create(
        rewriter, op.getLoc(), result_vector_type, source_memref, offsets,
        permutation_map_attr, pad, /*mask=*/mlir::Value(), in_bounds_attr);
    ms::YieldOp::create(rewriter, op.getLoc(), in_bounds_read);

    // Out-of-bounds branch (Else)
    rewriter.setInsertionPointToStart(if_op.elseBlock());

    mlir::Value mask = GetMask(
        rewriter, op.getLoc(), offsets,
        mlir::cast<mlir::MemRefType>(source_memref.getType()),
        result_vector_type.getShape(), source_memref, result_vector_type);

    mlir::ArrayAttr out_of_bounds_attr =
        GetInBoundsAttr(rewriter, result_vector_type.getRank(), false);

    mlir::Value masked_read = mlir::vector::TransferReadOp::create(
        rewriter, op.getLoc(), result_vector_type, source_memref, offsets,
        permutation_map_attr, pad, mask, out_of_bounds_attr);
    ms::YieldOp::create(rewriter, op.getLoc(), masked_read);

    rewriter.replaceOp(op, if_op.getResult(0));
    return mlir::success();
  }
};

struct ConvertInsertTile
    : public mlir::OpConversionPattern<xtile::InsertTileOp> {
  using mlir::OpConversionPattern<xtile::InsertTileOp>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::InsertTileOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Value source_vector = adaptor.getSource();
    mlir::VectorType source_vector_type =
        mlir::cast<mlir::VectorType>(source_vector.getType());

    mlir::ValueRange offsets = adaptor.getOffsets();
    mlir::Value dest_memref = adaptor.getDestination();

    // Check if in bounds
    mlir::Value is_in_bounds = GetIsInBoundsCondition(
        rewriter, op.getLoc(), offsets,
        mlir::cast<mlir::MemRefType>(dest_memref.getType()),
        source_vector_type.getShape(), dest_memref);

    // Generate scf.if (no results)
    ms::IfOp if_op = ms::IfOp::create(rewriter, op.getLoc(), is_in_bounds,
                                      /*withElseRegion=*/true);

    // In-bounds branch (Then)
    rewriter.setInsertionPointToStart(if_op.thenBlock());

    mlir::AffineMap permutation_map = mlir::vector::getTransferMinorIdentityMap(
        mlir::cast<mlir::ShapedType>(dest_memref.getType()),
        source_vector_type);
    mlir::AffineMapAttr permutation_map_attr =
        mlir::AffineMapAttr::get(permutation_map);
    mlir::ArrayAttr in_bounds_attr =
        GetInBoundsAttr(rewriter, source_vector_type.getRank(), true);

    mlir::vector::TransferWriteOp::create(
        rewriter, op.getLoc(), source_vector, dest_memref, offsets,
        permutation_map_attr, /*mask=*/mlir::Value(), in_bounds_attr);

    // Out-of-bounds branch (Else)
    rewriter.setInsertionPointToStart(if_op.elseBlock());

    mlir::Value mask =
        GetMask(rewriter, op.getLoc(), offsets,
                mlir::cast<mlir::MemRefType>(dest_memref.getType()),
                source_vector_type.getShape(), dest_memref, source_vector_type);

    mlir::ArrayAttr out_of_bounds_attr =
        GetInBoundsAttr(rewriter, source_vector_type.getRank(), false);

    mlir::vector::TransferWriteOp::create(
        rewriter, op.getLoc(), source_vector, dest_memref, offsets,
        permutation_map_attr, mask, out_of_bounds_attr);

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

template <typename OpTy>
struct VectorizeElementwiseOp : public mlir::OpConversionPattern<OpTy> {
  using mlir::OpConversionPattern<OpTy>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<OpTy>(op, new_type, adaptor.getOperands(),
                                      op->getAttrs());
    return mlir::success();
  }
};

template <typename... Ops>
void populateVectorizePatterns(mlir::TypeConverter& converter,
                               mlir::RewritePatternSet& patterns) {
  patterns.add<VectorizeElementwiseOp<Ops>...>(converter,
                                               patterns.getContext());
}

class VectorizeXTilePass
    : public impl::VectorizeXTilePassBase<VectorizeXTilePass> {
 public:
  using VectorizeXTilePassBase::VectorizeXTilePassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::TypeConverter type_converter;
    type_converter.addConversion(
        [](mlir::Type type) -> std::optional<mlir::Type> {
          if (auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
            return mlir::VectorType::get(tensor_type.getShape(),
                                         tensor_type.getElementType());
          }
          return type;
        });

    type_converter.addSourceMaterialization(
        [](mlir::OpBuilder& builder, mlir::Type result_type,
           mlir::ValueRange inputs, mlir::Location loc) -> mlir::Value {
          return mlir::UnrealizedConversionCastOp::create(builder, loc,
                                                          result_type, inputs)
              .getResult(0);
        });

    type_converter.addTargetMaterialization(
        [](mlir::OpBuilder& builder, mlir::Type result_type,
           mlir::ValueRange inputs, mlir::Location loc) -> mlir::Value {
          return mlir::UnrealizedConversionCastOp::create(builder, loc,
                                                          result_type, inputs)
              .getResult(0);
        });

    mlir::ConversionTarget target(*context);
    target.addLegalDialect<mlir::vector::VectorDialect>();
    target.addLegalDialect<ma::ArithDialect>();

    target.addLegalDialect<mm::MathDialect>();
    target.addLegalDialect<mlir::tensor::TensorDialect>();
    target.addLegalDialect<xtile::XTileDialect>();  // Keep other XTile ops
    target.addLegalDialect<xla::XlaDialect>();
    target.addLegalDialect<shlo::StablehloDialect>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addIllegalOp<xtile::ExtractTileOp, xtile::InsertTileOp>();
    target.addLegalOp<mlir::UnrealizedConversionCastOp>();
    target.addDynamicallyLegalDialect<ma::ArithDialect, mm::MathDialect>(
        [&](mlir::Operation* op) { return type_converter.isLegal(op); });

    mlir::RewritePatternSet patterns(context);
    patterns.add<ConvertExtractTile, ConvertInsertTile>(type_converter,
                                                        context);
    populateVectorizePatterns<
        ma::AddFOp, ma::AddIOp, ma::SubFOp, ma::SubIOp, ma::MulFOp, ma::MulIOp,
        ma::DivFOp, ma::DivSIOp, ma::DivUIOp, ma::RemFOp, ma::RemSIOp,
        ma::RemUIOp, ma::MaximumFOp, ma::MaxSIOp, ma::MaxUIOp, ma::MinimumFOp,
        ma::MinSIOp, ma::MinUIOp, ma::AndIOp, ma::OrIOp, ma::XOrIOp, ma::NegFOp,
        ma::SelectOp, ma::CmpFOp, ma::CmpIOp, ma::ExtFOp, ma::TruncFOp,
        ma::ExtSIOp, ma::ExtUIOp, ma::FPToSIOp, ma::FPToUIOp, ma::SIToFPOp,
        ma::UIToFPOp, ma::TruncIOp, ma::IndexCastOp, mm::AbsIOp, mm::AbsFOp,
        mm::CeilOp, mm::FloorOp, mm::RoundEvenOp, mm::AcosOp, mm::AcoshOp,
        mm::AsinOp, mm::AsinhOp, mm::Atan2Op, mm::AtanhOp, mm::CosOp,
        mm::CoshOp, mm::ExpOp, mm::ErfOp, mm::ExpM1Op, mm::LogOp, mm::Log1pOp,
        mm::IPowIOp, mm::PowFOp, mm::RsqrtOp, mm::SinOp, mm::SinhOp, mm::SqrtOp,
        mm::TanOp, mm::TanhOp, mm::CbrtOp, mm::IsFiniteOp>(type_converter,
                                                           patterns);

    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target,
                                                  std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace xla::cpu
