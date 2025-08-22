import yaml
import time
import os
import tempfile

def test_yaml_list_performance():
    """
    测试PyYAML处理不同长度列表的性能
    """
    # 定义测试的列表长度
    test_lengths = [100, 1000, 5000, 10000, 50000, 100000, 1000000]
    
    # 存储测试结果
    results = []
    
    for length in test_lengths:
        print(f"测试列表长度: {length}")
        
        # 创建测试数据 - 字符串列表
        test_data = [f"item_qwdasdascaascascasdasdaasd{i}" for i in range(length)]
        
        # 测试写入性能
        start_time = time.time()
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as f:
            yaml.dump(test_data, f)
            file_path = f.name
        write_time = time.time() - start_time
        
        # 获取文件大小
        file_size = os.path.getsize(file_path)
        
        # 测试读取性能
        start_time = time.time()
        with open(file_path, 'r') as f:
            loaded_data = yaml.safe_load(f)
        read_time = time.time() - start_time
        
        # 验证数据一致性
        data_consistent = (len(loaded_data) == length)
        
        # 记录结果
        result = {
            'length': length,
            'write_time': write_time,
            'read_time': read_time,
            'file_size': file_size,
            'data_consistent': data_consistent
        }
        results.append(result)
        
        # 清理临时文件
        os.unlink(file_path)
        
        print(f"  写入时间: {write_time:.4f}秒")
        print(f"  读取时间: {read_time:.4f}秒")
        print(f"  文件大小: {file_size} 字节")
        print(f"  数据一致性: {data_consistent}")
        print("-" * 40)
    
    # 输出汇总结果
    print("\n汇总结果:")
    print(f"{'列表长度':<10} {'写入时间(秒)':<15} {'读取时间(秒)':<15} {'文件大小(字节)':<15} {'一致性':<8}")
    print("=" * 70)
    for result in results:
        print(f"{result['length']:<10} {result['write_time']:<15.4f} {result['read_time']:<15.4f} {result['file_size']:<15} {result['data_consistent']:<8}")
    
    return results

def test_different_data_types():
    """
    测试不同类型数据的性能差异
    """
    length = 10000
    print(f"\n测试不同类型数据 (长度: {length}):")
    print("-" * 50)
    
    # 字符串列表
    string_data = [f"string_item_{i}" for i in range(length)]
    start_time = time.time()
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as f:
        yaml.dump(string_data, f)
        string_file = f.name
    string_write_time = time.time() - start_time
    string_file_size = os.path.getsize(string_file)
    
    # 数字列表
    number_data = [i for i in range(length)]
    start_time = time.time()
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as f:
        yaml.dump(number_data, f)
        number_file = f.name
    number_write_time = time.time() - start_time
    number_file_size = os.path.getsize(number_file)
    
    # 字典列表
    dict_data = [{"id": i, "name": f"name_{i}", "value": i*2} for i in range(length)]
    start_time = time.time()
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as f:
        yaml.dump(dict_data, f)
        dict_file = f.name
    dict_write_time = time.time() - start_time
    dict_file_size = os.path.getsize(dict_file)
    
    # 清理临时文件
    for file_path in [string_file, number_file, dict_file]:
        os.unlink(file_path)
    
    print(f"{'数据类型':<10} {'写入时间(秒)':<15} {'文件大小(字节)':<15}")
    print("-" * 40)
    print(f"{'字符串':<10} {string_write_time:<15.4f} {string_file_size:<15}")
    print(f"{'数字':<10} {number_write_time:<15.4f} {number_file_size:<15}")
    print(f"{'字典':<10} {dict_write_time:<15.4f} {dict_file_size:<15}")

if __name__ == "__main__":
    print("YAML列表性能测试")
    print("=" * 50)
    
    # 测试不同长度列表的性能
    test_yaml_list_performance()
    
    # 测试不同数据类型的性能
    test_different_data_types()